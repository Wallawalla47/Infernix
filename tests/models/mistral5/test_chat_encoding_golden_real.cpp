// Mistral 5's chat encoding (models/mistral5/frontend/chat_encoding.h) against mistral-common's v15 encoding of the
// same conversations (tests/fixtures/mistral5/chat_golden.json, from generate_chat_golden.py: serving-mode
// normalization, validation and encoding), and its Python JSON (python_json.h) against Python's own json.loads /
// json.dumps(ensure_ascii=False) of the golden's JSON texts (tricky literals, 300 random binary64 values, 300 random
// decimal literals). A case the reference refuses must throw ChatEncodingError; any other must give the same ids.
//
//   INFERNIX_TEST_MISTRAL5_TEKKEN  the checkpoint's tekken.json (the golden records the byte count it was made from;
//                                  another file skips)

#include "models/mistral5/frontend/chat_encoding.h"
#include "models/mistral5/frontend/python_json.h"
#include "real_test_env.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
namespace mistral5 = infernix::models::mistral5;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

// The checkpoint's image config (params.json's vision encoder: patch 14, max side 1540, merge 2).
mistral5::VisionConfig vision() {
    mistral5::VisionConfig config;
    config.patch          = 14;
    config.max_image_size = 1540;
    config.merge          = 2;
    return config;
}

// A golden message; its image parts ({"image": [width, height]}) add their grids to `grids`.
infernix::ChatMessage message(const Json& m, std::vector<mistral5::ImageGrid>& grids) {
    infernix::ChatMessage out;
    const std::string role = m.at("role").get<std::string>();
    out.role = role == "system"      ? infernix::ChatRole::System
               : role == "developer" ? infernix::ChatRole::Developer
               : role == "user"      ? infernix::ChatRole::User
               : role == "assistant" ? infernix::ChatRole::Assistant
                                     : infernix::ChatRole::Tool;
    for (const Json& part : m.value("parts", Json::array())) {
        if (part.is_object()) {
            out.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Media});
            grids.push_back(mistral5::image_grid(part.at("image").at(0).get<int>(), part.at("image").at(1).get<int>(),
                                                 vision()));
            continue;
        }
        out.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = part.get<std::string>()});
    }
    out.reasoning_content = m.value("reasoning", std::string());
    for (const Json& call : m.value("tool_calls", Json::array())) {
        out.tool_calls.push_back(infernix::ToolCall{.id             = call.at("id").get<std::string>(),
                                                    .name           = call.at("name").get<std::string>(),
                                                    .arguments_json = call.at("arguments").get<std::string>()});
    }
    out.tool_call_id = m.value("tool_call_id", std::string());
    return out;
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
        const Json golden =
            Json::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "mistral5" /
                                  "chat_golden.json"));
        if (golden.at("tekken_json_bytes").get<std::size_t>() != tekken_json.size()) {
            std::cout << "skip: the tekken.json is not the one the golden ids were made with\n";
            return 77;
        }
        const infernix::text::Tokenizer tokenizer(
            {.tokenizer_json = tekken_json, .pipeline = infernix::text::TokenizerPipeline::Tekken});
        const mistral5::ChatTokens tokens = mistral5::ChatTokens::of(tokenizer);
        int failures = 0;
        const auto fail = [&](const std::string& what) {
            if (++failures <= 30) { std::cerr << "FAIL: " << what << '\n'; }
        };

        // Python's json, text by text.
        std::size_t json_texts = 0, json_refused = 0;
        for (const Json& item : golden.at("json")) {
            const std::string text = item.at("text").get<std::string>();
            ++json_texts;
            std::optional<std::string> actual;
            try {
                if (const auto value = mistral5::python_json::loads(text)) { actual = mistral5::python_json::dumps(*value); }
            } catch (const std::invalid_argument&) {}
            const Json& expected = item.at("dumped");
            if (expected.is_null()) {
                ++json_refused;
                if (actual) { fail("json " + Json(text).dump() + ": parsed to " + *actual + " where Python raises"); }
            } else if (!actual || *actual != expected.get<std::string>()) {
                fail("json " + Json(text).dump() + ": " + (actual ? *actual : std::string("refused")) + ", Python " +
                     expected.get<std::string>());
            }
        }

        // The conversations.
        std::size_t encoded = 0, refused = 0;
        for (const Json& item : golden.at("cases")) {
            const std::string name = item.at("name").get<std::string>();
            std::vector<infernix::ChatMessage> messages;
            std::vector<mistral5::ImageGrid> grids;
            for (const Json& m : item.at("messages")) { messages.push_back(message(m, grids)); }
            std::vector<std::string> tool_jsons;
            for (const Json& tool : item.value("tools", Json::array())) { tool_jsons.push_back(tool.dump()); }
            std::vector<int> actual;
            std::string error;
            try {
                mistral5::ChatRequest request{.messages = messages, .tool_jsons = tool_jsons,
                                              .continue_final = item.value("continue", false),
                                              .whole_chat     = item.value("whole_chat", false),
                                              .images         = grids};
                if (item.contains("effort")) { request.effort = mistral5::effort_from_name(item.at("effort").get<std::string>()); }
                if (item.contains("response_format")) {
                    const Json& format = item.at("response_format");
                    if (format.at("type") == "json_object") {
                        request.json_schema = std::string(mistral5::kJsonObjectSchema);
                    } else if (format.at("type") == "json_schema") {
                        request.json_schema = format.at("schema_text").get<std::string>();
                    }
                }
                std::vector<mistral5::ImageSpan> spans;
                actual = mistral5::encode_chat(tokenizer, tokens, request, nullptr, &spans);
                // Every image once, each span its own image's tokens (sizes differ where results are reordered).
                std::vector<bool> seen(grids.size(), false);
                bool spans_ok = spans.size() == grids.size();
                for (const mistral5::ImageSpan& span : spans) {
                    if (!spans_ok || span.source >= grids.size() || seen[span.source]) {
                        spans_ok = false;
                        break;
                    }
                    seen[span.source] = true;
                    std::vector<int> want;
                    mistral5::append_image_tokens(grids[span.source], mistral5::ImageTokens{tokens.img, tokens.img_break,
                                                                                            tokens.img_end}, want);
                    spans_ok = span.length == want.size() && span.begin + span.length <= actual.size() &&
                               std::equal(want.begin(), want.end(), actual.begin() + static_cast<std::ptrdiff_t>(span.begin));
                }
                if (!spans_ok) { fail(name + ": image spans do not map to their images"); }
                if (name.starts_with("reversed tool results") && (spans.size() != 2 || spans[0].source != 1)) {
                    fail(name + ": the first span is not the first call's (the second part's) image");
                }
            } catch (const mistral5::ChatEncodingError& e) {
                error = e.what();
            }
            if (item.contains("refused")) {
                ++refused;
                if (error.empty()) { fail(name + ": encoded where the reference refuses (" + item.at("refused").get<std::string>() + ")"); }
                continue;
            }
            ++encoded;
            const std::vector<int> expected = item.at("tokens").get<std::vector<int>>();
            if (!error.empty()) {
                fail(name + ": refused (" + error + ") where the reference encodes");
            } else if (actual != expected) {
                std::size_t at = 0;
                while (at < actual.size() && at < expected.size() && actual[at] == expected[at]) { ++at; }
                fail(name + ": ids differ from position " + std::to_string(at) + "\n  expected " +
                     tokenizer.decode_bytes(std::span<const int>(expected).subspan(at)) + "\n  actual   " +
                     tokenizer.decode_bytes(std::span<const int>(actual).subspan(at)));
            }
        }
        std::cout << encoded << " conversations encoded and " << refused << " refused as mistral-common "
                  << golden.at("mistral_common").get<std::string>() << " does; " << json_texts << " JSON texts ("
                  << json_refused << " refused) as Python's json; " << failures << " failures\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
