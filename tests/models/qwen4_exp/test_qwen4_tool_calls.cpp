// Qwen4-35B-A3B's default tool-call reading (qwen4_reference_calls.h) against its release's reference parser,
// qwen4_detector.py: the golden turns of generate_qwen4_tool_call_golden.py (tests/fixtures/qwen4_exp/
// qwen4_tool_call_golden.json), each fed to the output decoder whole, a byte at a time and in 7-byte pieces. The
// content (streamed text and the turn's terminal text) equals the reference's, and the calls equal its calls: names,
// and arguments as JSON values. With --tolerant-tool-calls the same contract reads with Infernix's own parser (a
// typed value the reference keeps as text is normalized there). CPU only.

#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/tool_contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json   = nlohmann::json;
namespace fi = infernix::models::qwen3_5::frontend;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

struct Turn {
    std::string content;
    std::vector<infernix::GeneratedToolCall> calls;
};

Turn decode(const std::shared_ptr<const fi::ToolCallOutputContract>& contract, const std::string& text,
            std::size_t piece, bool tolerant) {
    fi::ToolCallOutputDecoder decoder(contract, 128, tolerant);
    Turn turn;
    for (std::size_t at = 0; at < text.size(); at += piece) {
        const std::string_view bytes = std::string_view(text).substr(at, piece);
        // The model's `<tool_call>` tokens, as the output session reports them (the reference reads the text).
        std::vector<std::size_t> tokens;
        for (std::size_t open = text.find("<tool_call>"); open != std::string::npos; open = text.find("<tool_call>", open + 1)) {
            if (open >= at && open < at + bytes.size()) { tokens.push_back(open - at); }
        }
        turn.content += decoder.feed({bytes, tokens});
    }
    auto terminal = decoder.finish();
    turn.content += terminal.content;
    turn.calls = std::move(terminal.tool_calls);
    return turn;
}

} // namespace

int main() {
    try {
        const auto golden = nlohmann::ordered_json::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" /
                                                  "qwen4_exp" / "qwen4_tool_call_golden.json"));
        std::vector<std::string> tools;
        for (const auto& tool : golden.at("tools")) { tools.push_back(tool.dump()); }
        const auto reference = fi::build_tool_call_output_contract(tools, {}, false, false, {}, /*reference_qwen4=*/true);
        check(reference != nullptr && reference->reference_qwen4, "the contract carries the reference flag");
        for (const auto& item : golden.at("cases")) {
            const std::string name = item.at("name").get<std::string>();
            const std::string text = item.at("text").get<std::string>();
            for (const std::size_t piece : {text.size() == 0 ? std::size_t{1} : text.size(), std::size_t{1}, std::size_t{7}}) {
                const Turn turn  = decode(reference, text, piece, false);
                const std::string label = name + " (pieces of " + std::to_string(piece) + ")";
                check(turn.content == item.at("content").get<std::string>(),
                      label + ": content '" + turn.content + "', reference '" + item.at("content").get<std::string>() + "'");
                const auto& calls = item.at("calls");
                check(turn.calls.size() == calls.size(), label + ": " + std::to_string(turn.calls.size()) +
                                                             " calls, reference " + std::to_string(calls.size()));
                for (std::size_t i = 0; i < std::min(turn.calls.size(), calls.size()); ++i) {
                    check(turn.calls[i].name == calls[i].at("name").get<std::string>(),
                          label + ": call " + std::to_string(i) + " name '" + turn.calls[i].name + "'");
                    // Compared in order: the reference keeps its keys in first-seen order (Python's dict).
                    const auto arguments = nlohmann::ordered_json::parse(turn.calls[i].arguments_json, nullptr, false);
                    check(arguments == calls[i].at("arguments"),
                          label + ": call " + std::to_string(i) + " arguments " + turn.calls[i].arguments_json +
                              ", reference " + calls[i].at("arguments").dump());
                }
            }
        }
        // --tolerant-tool-calls reads the same contract with Infernix's own parser: `True` for a boolean is true there,
        // where the reference keeps the text.
        {
            const std::string text = "<tool_call>\n<function=typed>\n<parameter=b>\nTrue\n</parameter>\n</function>\n</tool_call>";
            const Turn reference_turn = decode(reference, text, text.size(), false);
            const Turn tolerant_turn  = decode(reference, text, text.size(), true);
            check(reference_turn.calls.size() == 1 && Json::parse(reference_turn.calls[0].arguments_json) == Json{{"b", "True"}},
                  "the reference keeps `True` as text");
            check(tolerant_turn.calls.size() == 1 && Json::parse(tolerant_turn.calls[0].arguments_json) == Json{{"b", true}},
                  "--tolerant-tool-calls reads `True` as true");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "OK qwen4 tool calls\n";
    return 0;
}
