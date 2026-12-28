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
        // RX-900: image_url.detail is applied as Serve applies it: 'low' scales the longest side to 512 pixels,
        // 'auto' and 'high' keep the native geometry, another profile is refused.
        const auto side_for = [&](const std::string& detail) {
            return accepts(input_file,
                           user_part(R"({"type":"image_url","image_url":{"url":)" + image + R"(,"detail":")" + detail + R"("}})"),
                           true)
                .messages[0].parts[0].media.image_max_long_side;
        };
        check(side_for("low") == 512 && side_for("high") == 0 && side_for("auto") == 0,
              "image_url.detail was not applied to the native CLI's image");
        check(rejects(input_file, user_part(R"({"type":"image_url","image_url":{"url":)" + image + R"(,"detail":"ultra"}})"), true),
              "an image_url.detail the frontends cannot apply was accepted");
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
    // RX-915: the results after parallel calls are a prefix of the calls (the template renders them without ids).
    check(rejects(input_file, "[" + calls + result("B", "y") + "]"),
          "a result of the second call without the first was accepted");
    check(accepts(input_file, "[" + calls + result("A", "x") + "]").messages.size() == 3,
          "a prefix of the parallel results was refused");
    check(rejects(input_file, R"([{"role":"user","content":"go"},)" + result("A", "x") + "]"),
          "a tool result with no preceding call was accepted");

    // DR-538: two calls of one assistant turn with the same id cannot be told apart by their result.
    check(rejects(input_file, R"([{"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[)" +
                                  call("A") + "," + call("A") + "]}," + result("A", "x") + "]"),
          "two calls sharing an id were accepted");
    // IC-D424: an empty first id does not let the second call's result pass alone.
    check(rejects(input_file, R"([{"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[)" +
                                  call("") + "," + call("B") + "]}," + result("B", "y") + "]"),
          "a second call's result alone was accepted beside an empty first id");

    // DR-982, DR-880 and DR-767: a scheme is case-insensitive, a file URI is parsed, and a UTF-8 path is a native path.
    check(accepts(input_file, user_part(R"({"type":"image","image":"DATA:image/png;BASE64,AAAA"})"), true)
                  .messages[0].parts[0].kind == infernix::MessagePartKind::Media,
          "a data URI with an upper-case scheme was not read as data");
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() /
                             ("infernix-prompt-input-media-" +
                              std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
        const std::u8string name = u8"café pic.png";
        const fs::path file      = dir / name;
        { std::ofstream(file, std::ios::binary) << "media"; }
        const std::u8string generic = file.generic_u8string();
        const std::string utf8_path(generic.begin(), generic.end());
        std::string json_path;
        for (const char c : utf8_path) { json_path += c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c); }
        std::string uri = "file:///";
        const bool rooted = !utf8_path.empty() && utf8_path[0] == '/';
        if (rooted) { uri = "file://"; }
        for (const char c : utf8_path) {
            const auto byte = static_cast<unsigned char>(c);
            if (byte >= 0x80 || c == ' ' || c == '%') {
                static const char digits[] = "0123456789ABCDEF";
                uri += '%';
                uri += digits[byte >> 4];
                uri += digits[byte & 15];
            } else {
                uri += c;
            }
        }
        // RX-919: the same file as `file:/path` (no authority) and with an upper-case `LOCALHOST` authority.
        for (const std::string& source : {json_path, uri, "FILE" + uri.substr(4), "file:" + uri.substr(7),
                                          "file://LOCALHOST" + uri.substr(7)}) {
            bool read = false;
            try {
                const infernix::PromptInput media =
                    accepts(input_file, user_part(R"({"type":"image","image":")" + source + R"("})"), true);
                read = media.messages[0].parts[0].media.bytes.size() == 5;
            } catch (const std::exception& error) { std::cerr << error.what() << '\n'; }
            check(read, "a UTF-8 path or a file URI naming an existing image was not read");
        }
        check(rejects(input_file, user_part(R"({"type":"image","image":"file://other-host/share/a.png"})"), true),
              "a file URI naming another host was read as a local path");
        std::error_code ignored;
        // A percent sign that starts no escape is part of the file name (file:///tmp/100%.png).
        { std::ofstream(dir / "100%.png", std::ios::binary) << "media"; }
        std::string literal_uri = uri.substr(0, uri.rfind('/') + 1) + "100%.png";
        {
            bool read = false;
            try {
                read = accepts(input_file, user_part(R"({"type":"image","image":")" + literal_uri + R"("})"), true)
                           .messages[0].parts[0].media.bytes.size() == 5;
            } catch (const std::exception& error) { std::cerr << error.what() << '\n'; }
            check(read, "a file URI with a literal percent sign was refused");
        }
        fs::remove_all(dir, ignored);
    }

    // DR-727: the prompt's media share one byte budget (256 MiB): two files that fit alone do not fit together.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() /
                             ("infernix-prompt-input-budget-" +
                              std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
        const std::string chunk(1U << 20, 'x');
        std::string parts;
        for (int index = 0; index < 2; ++index) {
            const fs::path file = dir / ("m" + std::to_string(index) + ".bin");
            std::ofstream out(file, std::ios::binary);
            for (int block = 0; block < 129; ++block) { out << chunk; }
            out.close();
            const std::u8string generic = file.generic_u8string();
            parts += std::string(index == 0 ? "" : ",") + R"({"type":"image","image":")" +
                     std::string(generic.begin(), generic.end()) + R"("})";
        }
        check(rejects(input_file, user_part(parts), true), "two media files past the prompt's byte budget were both read");
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }


    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
