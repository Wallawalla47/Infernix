// Qwen4-35B-A3B's tool calls, read by Infernix's parser against its release's reference parser, qwen4_detector.py: the
// golden turns of generate_qwen4_tool_call_golden.py (tests/fixtures/qwen4_exp/qwen4_tool_call_golden.json). Three
// readings: the unconstrained route (`tool_constraints: auto`) strict and with --tolerant-tool-calls, and the
// constrained route (the default) for each turn its grammar admits (one it refuses cannot be generated there). Each
// turn is fed to the output decoder whole, a byte at a time and in 7-byte pieces, and reads alike however it is fed.
// Its content (streamed text and the turn's terminal text) and calls (names, and arguments as JSON values) equal the
// reference's, except on the turns listed below, where Infernix's parser reads malformed or loosely typed output
// differently by design; a listed turn that comes to agree fails, so the lists stay the parsers' actual differences.
// CPU only.

#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/tool_contract.h"
#include "models/qwen3_5/frontend/tool_grammar.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fi = infernix::models::qwen3_5::frontend;
using OrderedJson = nlohmann::ordered_json;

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
    infernix::ToolCallParseDiagnostics diagnostics;
};

// The turn as one line: content, then each call's name and arguments (key order kept: the reference keeps its keys in
// first-seen order, Python's dict).
std::string describe(const std::string& content, const std::vector<std::pair<std::string, OrderedJson>>& calls) {
    std::string out = "content " + OrderedJson(content).dump();
    for (const auto& [name, arguments] : calls) { out += ", " + name + arguments.dump(); }
    return out;
}

std::string describe(const Turn& turn) {
    std::vector<std::pair<std::string, OrderedJson>> calls;
    for (const auto& call : turn.calls) {
        calls.emplace_back(call.name, OrderedJson::parse(call.arguments_json, nullptr, false));
    }
    return describe(turn.content, calls);
}

Turn decode(const std::shared_ptr<const fi::ToolCallOutputContract>& contract, const std::string& text,
            std::size_t piece, bool tolerant) {
    fi::ToolCallOutputDecoder decoder(contract, 128, tolerant);
    Turn turn;
    for (std::size_t at = 0; at < text.size(); at += piece) {
        const std::string_view bytes = std::string_view(text).substr(at, piece);
        // The model's `<tool_call>` tokens, as the output session reports them.
        std::vector<std::size_t> tokens;
        for (std::size_t open = text.find("<tool_call>"); open != std::string::npos; open = text.find("<tool_call>", open + 1)) {
            if (open >= at && open < at + bytes.size()) { tokens.push_back(open - at); }
        }
        turn.content += decoder.feed({bytes, tokens});
    }
    auto terminal = decoder.finish();
    turn.content += terminal.content;
    turn.calls       = std::move(terminal.tool_calls);
    turn.diagnostics = terminal.diagnostics;
    return turn;
}

// Byte tokens 0-255, EOS 256, the model's `<tool_call>` token and its `</think>` token: the constrained route's grammar
// over a vocabulary that spells any text.
constexpr std::int32_t kEos      = 256;
constexpr std::int32_t kToolCall = 257;

infernix::text::GrammarCompiler compiler() {
    std::vector<std::string> tokens;
    for (int i = 0; i < 256; ++i) tokens.emplace_back(1, static_cast<char>(i));
    tokens.emplace_back();
    tokens.emplace_back("<tool_call>");
    tokens.emplace_back("</think>");
    return {std::move(tokens), {kEos}, 32 * 1024 * 1024};
}

// Whether the constrained route's grammar admits the turn, each `<tool_call>` written as the model's token, and its end.
bool admitted(infernix::text::GrammarCompiler& compiled, const fi::ToolCallOutputContract& contract, std::string_view text) {
    auto matcher = fi::compile_tool_grammar(compiled, contract, kToolCall, {}, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    const auto allowed = [&](std::int32_t token) {
        return matcher->masks({}, words) == 0 && (words[token / 32] >> (token % 32) & 1U) != 0;
    };
    for (std::size_t at = 0; at < text.size();) {
        std::int32_t token = static_cast<unsigned char>(text[at]);
        std::size_t size   = 1;
        if (text.substr(at).starts_with("<tool_call>")) {
            token = kToolCall;
            size  = std::string_view("<tool_call>").size();
        }
        if (!allowed(token)) { return false; }
        matcher->accept(token);
        matcher->confirm();
        at += size;
    }
    return allowed(kEos);
}

// The golden turns Infernix's parser reads differently from the reference, by reading: Infernix's documented reading
// (serving.md: value conversion, tolerant recovery, held whitespace) for every Qwen model, pinned where it is a choice
// by the parser's own tests (tests/test_tool_call_parser.cpp: integral JSON numbers keep their lexemes; the tolerant
// suffix is dropped and reported).
//  Every reading:
//   one call: the content's whitespace before the first call is trimmed ("I'll check." for "I'll check.\n\n").
//   values not of their type: a value that is JSON (or Python's True/False/None) is decoded whatever the property's type
//     (`true` for a number, `[1]` for an object); the reference keeps such a value as text.
//   integral floats: an integer property keeps `5.0` and `1e3` as numbers 5.0 and 1000.0 (the reference makes them
//     integers), a `type` is not read case-insensitively (`INTEGER`), and a union of null and integer takes `4.5`.
//   unions, lists and enums: `null` for a nullable property is null (the reference keeps "null" text where the first
//     non-null type is not null); an enum mixing types is a string property (`[1]` stays text).
//   empty value: an empty value of a non-string property is left out (the reference keeps "").
//   opener spelled in prose: a `<tool_call>` inside Markdown code is the answer's text, not the region's start.
//   first call malformed, second complete: a value without its `\n</parameter>` runs on (the constrained route) or
//     the region is text (all-or-nothing, and tolerant: a second call is not recovered after a malformed first).
//  The unconstrained route (malformed framing the constrained grammar refuses):
//   two calls with text between and after: strict, the region is text; tolerant recovers the first call and drops
//     the rest as its suffix, the second call too.
//   undeclared tool (strict only: tolerant keeps an undeclared name a call), crlf framing (a value keeps its `\r\n`),
//   missing line break after the opener (read as a call), unclosed call and parameter without a leading line break
//   (the region is text), empty name skipped (the nameless call is text), key kept as written (a key is stripped),
//   line-start closer inside a value (closing lines followed by more value text are the value's).
const std::set<std::string> kEveryReading = {"one call", "values not of their type", "integral floats",
                                             "unions, lists and enums", "empty value", "opener spelled in prose",
                                             "first call malformed, second complete"};
const std::set<std::string> kUnconstrained = {"two calls with text between and after", "crlf framing",
                                              "missing line break after the opener", "unclosed call",
                                              "empty name skipped", "key kept as written",
                                              "line-start closer inside a value",
                                              "parameter without a leading line break"};

std::set<std::string> joined(std::initializer_list<const std::set<std::string>*> sets) {
    std::set<std::string> out;
    for (const auto* set : sets) { out.insert(set->begin(), set->end()); }
    return out;
}

const std::set<std::string> kStrictDifferences      = [] {
    auto out = joined({&kEveryReading, &kUnconstrained});
    out.insert("undeclared tool");
    return out;
}();
const std::set<std::string> kTolerantDifferences    = joined({&kEveryReading, &kUnconstrained});
const std::set<std::string> kConstrainedDifferences = kEveryReading;

// One reading of a golden turn: alike however it is fed, and equal to the reference unless listed.
void compare(const std::string& name, const std::string& mode, const std::string& text, const std::string& reference,
             const std::shared_ptr<const fi::ToolCallOutputContract>& contract, bool tolerant,
             const std::set<std::string>& differences) {
    std::string whole;
    try {
        whole = describe(decode(contract, text, std::max<std::size_t>(text.size(), 1), tolerant));
        for (const std::size_t piece : {std::size_t{1}, std::size_t{7}}) {
            const std::string fed = describe(decode(contract, text, piece, tolerant));
            check(fed == whole, name + " (" + mode + ", pieces of " + std::to_string(piece) + "): " + fed + ", whole " + whole);
        }
    } catch (const std::exception& error) {
        check(false, name + " (" + mode + "): the decoder failed: " + error.what());
        return;
    }
    if (differences.contains(name)) {
        check(whole != reference, name + " (" + mode + "): listed as a difference but agrees with the reference");
    } else {
        check(whole == reference, name + " (" + mode + "): " + whole + "; reference " + reference);
    }
}

} // namespace

int main() {
    try {
        const auto golden = OrderedJson::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" /
                                                         "qwen4_exp" / "qwen4_tool_call_golden.json"));
        std::vector<std::string> tools;
        for (const auto& tool : golden.at("tools")) { tools.push_back(tool.dump()); }
        // The request's declared tools, as a request with no tool choice reads them: the unconstrained route's contract
        // (`tool_constraints: auto` with these open tools) and the default constrained one. Qwen4's template joins a
        // turn's calls directly (CompiledChatTemplate::calls_joined), which the constrained route's call framing reads.
        const auto declarations = fi::build_tool_call_output_contract(tools, {}, false, false, {}, /*joined_calls=*/true);
        infernix::ToolChoice automatic;
        automatic.constraints  = infernix::ToolConstraintMode::Automatic;
        const auto free_route  = fi::select_tool_call_contract(declarations, automatic);
        const auto constrained = fi::select_tool_call_contract(declarations, infernix::ToolChoice{});
        check(free_route != nullptr && !free_route->constrained && constrained != nullptr && constrained->constrained,
              "the golden tools select an unconstrained and a constrained route");
        auto compiled = compiler();
        std::size_t generable = 0;
        for (const auto& item : golden.at("cases")) {
            const std::string name = item.at("name").get<std::string>();
            const std::string text = item.at("text").get<std::string>();
            std::vector<std::pair<std::string, OrderedJson>> calls;
            for (const auto& call : item.at("calls")) {
                calls.emplace_back(call.at("name").get<std::string>(), call.at("arguments"));
            }
            const std::string reference = describe(item.at("content").get<std::string>(), calls);
            compare(name, "strict", text, reference, free_route, false, kStrictDifferences);
            compare(name, "tolerant", text, reference, free_route, true, kTolerantDifferences);
            if (name == "two calls with text between and after") {
                // Tolerant reading drops the suffix after the first call, the second call with it: reported, not silent.
                const Turn turn = decode(free_route, text, text.size(), true);
                check(turn.diagnostics.tolerant_recovered &&
                          turn.diagnostics.fallback_reason == infernix::ToolCallParseFallbackReason::TruncatedTail,
                      name + " (tolerant): the dropped suffix is not reported as tolerant_recovered / truncated_tail");
            }
            if (admitted(compiled, *constrained, text)) {
                ++generable;
                // The constrained route (the default) with --tolerant-tool-calls off and on (Qwen4-35B's default).
                compare(name, "constrained", text, reference, constrained, false, kConstrainedDifferences);
                compare(name, "constrained tolerant", text, reference, constrained, true, kConstrainedDifferences);
            } else {
                std::cout << "constrained grammar refuses: " << name << '\n';
                check(!kConstrainedDifferences.contains(name), name + ": listed for the constrained route, which refuses it");
            }
        }
        std::cout << generable << " of " << golden.at("cases").size() << " golden turns generable on the constrained route\n";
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
