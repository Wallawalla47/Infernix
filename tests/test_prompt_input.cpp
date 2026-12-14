#include "product/prompt_input/prompt_input.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

class TemporaryInput final {
public:
    TemporaryInput()
        : path_(std::filesystem::temp_directory_path() /
                ("infernix-prompt-input-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                 ".json")) {}

    ~TemporaryInput() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    TemporaryInput(const TemporaryInput&)            = delete;
    TemporaryInput& operator=(const TemporaryInput&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    // Replaces the file's bytes.
    void write(const std::string& text) const {
        std::ofstream output(path_, std::ios::binary | std::ios::trunc);
        output << text;
    }

private:
    std::filesystem::path path_;
};

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

// True when parsing `text` as the messages file throws.
bool rejects(const TemporaryInput& file, const std::string& text, bool vision = false) {
    file.write(text);
    try {
        (void)infernix::product::prompt_from_messages(file.path(), false, vision);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

infernix::PromptInput accepts(const TemporaryInput& file, const std::string& text, bool vision = false) {
    file.write(text);
    return infernix::product::prompt_from_messages(file.path(), false, vision);
}

std::string call(const std::string& id) {
    return R"({"id":")" + id + R"(","type":"function","function":{"name":"probe","arguments":{}}})";
}

std::string result(const std::string& id, const std::string& text) {
    return R"({"role":"tool","tool_call_id":")" + id + R"(","content":")" + text + R"("})";
}

} // namespace

int main() {
    TemporaryInput input_file;
    const std::string tool =
        R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})";
    const std::string arguments = R"({"zeta":"last","alpha":1})";
    const infernix::PromptInput prompt = accepts(
        input_file, "{\"tools\":[" + tool +
                        "],\"messages\":[{\"role\":\"user\",\"content\":\"probe\"},"
                        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\","
                        "\"type\":\"function\",\"function\":{\"name\":\"probe\",\"arguments\":" +
                        arguments + "}}]}]}");
    check(prompt.options.tool_jsons == std::vector<std::string>{tool} && prompt.messages.size() == 2 &&
              prompt.messages[1].tool_calls.size() == 1 &&
              prompt.messages[1].tool_calls.front().arguments_json == arguments,
          "local messages JSON changed prompt-bearing object member order");

    // The whole file is one JSON value: terminal whitespace is fine, a second value or text is not.
    const std::string one = R"([{"role":"user","content":"a"}])";
    check(accepts(input_file, one + " \r\n\t\n").messages.size() == 1,
          "terminal whitespace after the messages was rejected");
    check(rejects(input_file, one + one), "a second messages array was ignored");
    check(rejects(input_file, one + " garbage"), "trailing text after the messages was ignored");
    check(rejects(input_file, one + "]"), "a trailing bracket after the messages was ignored");

    // An explicit part type decides the part; fields of another kind are refused, never dropped.
    const std::string image = R"("data:image/png;base64,AAAA")";
    auto user_part = [](const std::string& part) {
        return R"([{"role":"user","content":[)" + part + "]}]";
    };
    check(rejects(input_file, user_part(R"({"type":"image","text":"caption","image":)" + image + "}"), true),
          "an image part with a caption was accepted (sent as text without its image)");
    check(rejects(input_file, user_part(R"({"text":"caption","image_url":{"url":)" + image + "}}"), true),
          "a part with text and image fields was accepted");
    check(rejects(input_file, user_part(R"({"type":"text","image":)" + image + "}"), true),
          "a text part with an image field was accepted");
    check(rejects(input_file, user_part(R"({"type":"image","text":"caption"})"), true),
          "an image part without a source was accepted");
    check(rejects(input_file, user_part(R"({"type":"audio","text":"x"})")), "an unsupported type was accepted");
    {
        const infernix::PromptInput media = accepts(input_file, user_part(R"({"type":"image","image":)" + image + "}"), true);
        check(media.messages.size() == 1 && media.messages[0].parts.size() == 1 &&
                  media.messages[0].parts[0].kind == infernix::MessagePartKind::Media &&
                  media.messages[0].parts[0].media.kind == infernix::MediaKind::Image,
              "an explicit image part was not acquired as an image");
        const infernix::PromptInput text = accepts(input_file, user_part(R"({"type":"text","text":"hi"})"));
        check(text.messages[0].parts.size() == 1 && text.messages[0].parts[0].text == "hi",
              "an explicit text part was not read as text");
        const infernix::PromptInput untyped = accepts(input_file, user_part(R"({"text":"hi"})"));
        check(untyped.messages[0].parts.size() == 1 && untyped.messages[0].parts[0].text == "hi",
              "an untyped text part was not read as text");
    }

    // Parallel results follow their calls; a result must name one of the preceding calls, once.
    const std::string calls = R"({"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[)" +
                              call("A") + "," + call("B") + "]},";
    {
        const infernix::PromptInput ordered =
            accepts(input_file, "[" + calls + result("B", "second") + "," + result("A", "first") + "]");
        check(ordered.messages.size() == 4 && ordered.messages[2].tool_call_id == "A" &&
                  ordered.messages[3].tool_call_id == "B",
              "parallel tool results were not put in their calls' order");
    }
    check(rejects(input_file, "[" + calls + R"({"role":"tool","content":"x"}, )" + result("B", "y") + "]"),
          "a tool result without a tool_call_id was accepted");
    check(rejects(input_file, "[" + calls + result("A", "x") + "," + result("Z", "y") + "]"),
          "a tool result naming no call was accepted");
    check(rejects(input_file, "[" + calls + result("A", "x") + "," + result("A", "y") + "]"),
          "a repeated tool result was accepted");
    check(rejects(input_file, R"([{"role":"user","content":"go"},)" + result("A", "x") + "]"),
          "a tool result with no preceding call was accepted");

    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
