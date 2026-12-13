// Qwen4's chat encoding (qwen4_35b_a3b-design.md §15, §16 rows 18-19): the artifact's Jinja compat template, rendered by
// the frontend's CompiledChatTemplate and encoded as the frontend encodes it (control tokens only from the template, data
// text ordinary), against the release's reference encoder (encoding_qwen4.py with tiktoken). The golden text and ids come
// from generate_qwen4_chat_golden.py (tests/fixtures/qwen4/qwen4_chat_golden.json): every thinking control,
// preserved and dropped reasoning, tools, tool rounds in and out of call order, and protocol strings inside data.
//
//   INFERNIX_TEST_QWEN4_TOKENIZER_DIR   tokenizer.json, tokenizer_config.json, generation_config.json and
//                                       chat_template.jinja (the two generators write them)
//
// The golden belongs to one chat_template.jinja (its byte count is recorded); another template skips.

#include "real_test_env.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/processor.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json; // a client's key order, as the frontend keeps it
namespace fi = infernix::models::qwen3_5::frontend;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

infernix::ChatRole role_of(const std::string& role) {
    if (role == "system") { return infernix::ChatRole::System; }
    if (role == "user") { return infernix::ChatRole::User; }
    if (role == "assistant") { return infernix::ChatRole::Assistant; }
    if (role == "tool") { return infernix::ChatRole::Tool; }
    throw std::invalid_argument("unknown role " + role);
}

std::vector<fi::ChatMessage> messages_of(const Json& messages) {
    std::vector<fi::ChatMessage> out;
    for (const Json& m : messages) {
        fi::ChatMessage message;
        message.role = role_of(m.at("role").get<std::string>());
        message.parts.push_back(fi::ChatPart::text_part(m.value("content", std::string())));
        message.reasoning_content = m.value("reasoning_content", std::string());
        message.tool_call_id      = m.value("tool_call_id", std::string());
        for (const Json& call : m.value("tool_calls", Json::array())) {
            message.tool_calls.push_back({.id             = call.at("id").get<std::string>(),
                                          .name           = call.at("function").at("name").get<std::string>(),
                                          .arguments_json = call.at("function").at("arguments").dump()});
        }
        out.push_back(std::move(message));
    }
    return out;
}

fi::ChatRenderOptions options_of(const Json& c) {
    fi::ChatRenderOptions options;
    const Json& controls = c.at("controls");
    if (controls.contains("thinking")) { options.enable_thinking = controls.at("thinking").get<bool>(); }
    if (controls.contains("preserve")) { options.preserve_thinking = controls.at("preserve").get<bool>(); }
    if (controls.contains("effort")) {
        const std::string effort = controls.at("effort").get<std::string>();
        options.reasoning_effort = effort == "none"   ? infernix::ReasoningEffort::None
                                   : effort == "low"  ? infernix::ReasoningEffort::Low
                                   : effort == "high" ? infernix::ReasoningEffort::High
                                                      : infernix::ReasoningEffort::XHigh;
    }
    if (c.at("tools").is_array()) {
        for (const Json& tool : c.at("tools")) { options.tool_jsons.push_back(tool.dump()); }
    }
    return options;
}

// The template's special-token variables as the frontend passes them (frontend.cpp: bos/eos/pad/... and
// additional_special_tokens from tokenizer_config.json).
nlohmann::ordered_json special_tokens_of(const std::string& tokenizer_config_json) {
    const auto config = nlohmann::ordered_json::parse(tokenizer_config_json);
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) { continue; }
        const auto& value = config[key];
        if (value.is_string()) {
            tokens[key] = value;
        } else if (value.is_object() && value.contains("content")) {
            tokens[key] = value.at("content");
        }
    }
    if (config.contains("additional_special_tokens")) { tokens["additional_special_tokens"] = config["additional_special_tokens"]; }
    return tokens;
}

} // namespace

int main() {
    const char* directory = ::infernix::test::test_env("INFERNIX_TEST_QWEN4_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_QWEN4_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(directory);
        if (!std::filesystem::exists(root / "chat_template.jinja")) {
            std::cout << "skip: no chat_template.jinja (generate_qwen4_chat_golden.py writes it)\n";
            return 77;
        }
        const std::string tokenizer_config = read_file(root / "tokenizer_config.json");
        const std::string chat_template    = read_file(root / "chat_template.jinja");
        const Json golden = Json::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" /
                                                  "qwen4" / "qwen4_chat_golden.json"));
        if (golden.at("chat_template_bytes").get<std::size_t>() != chat_template.size()) {
            std::cout << "skip: the chat_template.jinja is not the one the golden was made with\n";
            return 77;
        }
        // As the frontend loads it (qwen3_5/frontend/resources.cpp): the pipeline the tokenizer.json selects (Qwen4's).
        const std::string tokenizer_json = read_file(root / "tokenizer.json");
        const infernix::text::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                                   .tokenizer_config_json  = tokenizer_config,
                                                   .generation_config_json = read_file(root / "generation_config.json"),
                                                   .pipeline = infernix::text::qwen_tokenizer_pipeline(tokenizer_json)});
        const auto compiled = fi::CompiledChatTemplate::resolve(chat_template, "chat_template.jinja",
                                                                special_tokens_of(tokenizer_config));
        int failures = 0;
        for (const Json& c : golden.at("cases")) {
            const std::string name     = c.at("name").get<std::string>();
            const std::string expected = c.at("text").get<std::string>();
            const auto rendered        = compiled.render(messages_of(c.at("messages")), options_of(c));
            const auto encoded         = fi::encode_rendered_chat(tokenizer, rendered);
            const auto ids             = c.at("ids").get<std::vector<int>>();
            bool ok                    = true;
            if (rendered.text != expected) {
                std::size_t at = 0;
                while (at < rendered.text.size() && at < expected.size() && rendered.text[at] == expected[at]) { ++at; }
                const std::size_t from = at > 40 ? at - 40 : 0;
                std::cerr << "FAIL " << name << ": text differs at byte " << at << "\n  rendered " << Json(rendered.text.substr(from, 100)).dump()
                          << "\n  encoder  " << Json(expected.substr(from, 100)).dump() << '\n';
                ok = false;
            } else if (encoded.input_ids != ids) {
                std::size_t at = 0;
                while (at < encoded.input_ids.size() && at < ids.size() && encoded.input_ids[at] == ids[at]) { ++at; }
                std::cerr << "FAIL " << name << ": ids differ at " << at << " (" << encoded.input_ids.size() << " against "
                          << ids.size() << " ids)\n";
                ok = false;
            }
            std::cout << (ok ? "  ok   " : "  FAIL ") << name << '\n';
            failures += ok ? 0 : 1;
        }
        std::cout << (failures == 0 ? "Qwen4 chat encoding matches the reference encoder\n" : "FAIL\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
