// A constrained call's arguments as they are written (CallStream) against the whole call's (read_tool_call): the same text
// however the body's bytes arrive, each piece whole characters, text values before their end and the others at it.

#include "models/muse_glimmer/frontend/tool_calls.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace mg = infernix::models::muse_glimmer;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

std::string body(const std::vector<std::pair<std::string, std::string>>& parameters) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"edit\">\n";
    for (const auto& [key, value] : parameters) { out += "<atem:parameter name=\"" + key + "\">" + value + "</atem:parameter>\n"; }
    return out + "</atem:invoke>\n</atem:function_calls>";
}

} // namespace

int main() {
    mg::ToolDeclarations tools;
    const std::string schema = R"({"type":"object","properties":{
        "path":{"type":"string"},"text":{"type":"string"},"count":{"type":"integer"},"list":{"type":"array"},
        "either":{"type":["string","integer"]},"maybe":{"type":["string","null"]},"free":{},"mode":{"enum":["a","b"]}}})";
    tools.tools.push_back({.name = "edit", .parameters = schema});
    tools.schemas["edit"] = schema;

    const std::string file = "int main() {\n\treturn \"a\\\\b\" != nullptr; // Caf\xC3\xA9 \xF0\x9F\x98\x80\n}\n</atem:para </atem:parameterx> <\r\n\x01";
    std::string deep; // 300 open brackets, and no JSON: a text (IC-D358)
    for (int line = 0; line < 300; ++line) { deep += "[0, 1)\n"; }
    const std::vector<std::vector<std::pair<std::string, std::string>>> calls = {
        {},
        {{"path", "src/a.cpp"}},
        {{"text", file}, {"count", "12"}, {"path", ""}},
        {{"count", " 7 "}, {"list", "[1, {\"x\": \"</b>\"}]"}, {"either", "12"}, {"maybe", "null"}, {"free", "{\"y\": 1.50}"}, {"mode", "a"}},
        {{"free", deep}, {"undeclared", deep}, {"path", "b.cpp"}},
        {{"either", "12 apples"}, {"maybe", "nullable"}, {"free", "plain \"text\""}, {"undeclared", "007"}, {"a &amp; b", "&amp; stays"}},
    };
    std::mt19937 rng(7);
    for (std::size_t c = 0; c < calls.size(); ++c) {
        const std::string whole = body(calls[c]), name = "call " + std::to_string(c);
        const mg::ToolCallRead read = mg::read_tool_call("edit", whole, tools);
        check(read.calls.size() == 1, name + ": the whole body is a call");
        if (read.calls.size() != 1) { continue; }
        for (int round = 0; round < 200; ++round) {
            mg::CallStream stream("edit", tools);
            std::string got;
            for (std::size_t at = 0; at < whole.size();) {
                const std::size_t n     = round == 0 ? whole.size() : round == 1 ? 1 : rng() % 9;
                const mg::CallStream was = stream; // a preview that is dropped leaves nothing
                (void)stream.feed("x");
                stream                  = was;
                const std::string piece = stream.feed(std::string_view(whole).substr(at, n));
                try {
                    (void)nlohmann::json(piece).dump();
                } catch (const nlohmann::json::exception&) { check(false, name + ": a piece that cuts a character"); }
                got += piece;
                at += n;
            }
            check(stream.complete() && got == read.calls[0].arguments_json,
                  name + ": " + got + ", expected " + read.calls[0].arguments_json);
            if (g_failures > 8) { return 1; }
        }
    }
    check(mg::read_tool_call("edit", body({{"free", deep}}), tools).calls.at(0).arguments_json == nlohmann::json{{"free", deep}}.dump(),
          "a value nested too deeply is its text");
    // A tool's schema is read again when its call opens, on the Engine's thread: 100,000 members take well under a second (IC-D359;
    // the parser before took six).
    {
        std::string wide = R"({"type":"object","properties":{)";
        for (int member = 0; member < 100000; ++member) { wide += (member ? ",\"p" : "\"p") + std::to_string(member) + "\":{}"; }
        mg::ToolDeclarations many;
        many.schemas["edit"] = wide + "}}";
        many.tools.push_back({.name = "edit", .parameters = many.schemas["edit"]});
        const auto began = std::chrono::steady_clock::now();
        const mg::CallStream opened("edit", many);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
#ifdef INFERNIX_MEMORY_CHECKS // every access is checked
        constexpr double kLimit = 40.0;
#else
        constexpr double kLimit = 2.0;
#endif
        check(seconds < kLimit, "a tool of 100,000 members took " + std::to_string(seconds) + " s to read");
    }
    // What a client has while the values are open: text at once, a number when it is whole.
    mg::CallStream stream("edit", tools);
    check(stream.feed("<atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:parameter name=\"text\">line 1\nli") == "{\"text\":\"line 1\\nli", "text as it comes");
    check(stream.feed("ne 2</atem:par") == "ne 2" && stream.feed("t").starts_with("</atem:part"), "bytes that may close it wait until they do not");
    check(stream.feed("</atem:parameter>\n<atem:parameter name=\"count\">12") == "\",\"count\":" && stream.feed("3</atem:parameter>") == "123", "a number at its end");
    check(!stream.complete(), "an open call");
    // A message that ends within the closing tags has written its call, but for the last brace; one that ends elsewhere has not.
    const std::string opened = "<atem:function_calls>\n<atem:invoke name=\"edit\">\n", value = "<atem:parameter name=\"text\">a</atem:parameter>";
    const auto ended = [&](const std::string& written) {
        mg::CallStream s("edit", tools);
        std::string got = s.feed(written);
        got += s.end();
        return std::pair(s.complete(), got);
    };
    const std::pair whole(true, std::string("{\"text\":\"a\"}"));
    for (std::size_t n = 0; n <= mg::kCallClosing.size(); ++n) {
        check(ended(opened + value + std::string(mg::kCallClosing.substr(0, n))) == whole, "a call that ends " + std::to_string(n) + " bytes into its closing tags");
    }
    for (const std::string& written : {opened, opened + "</atem:inv", opened + "<atem:parameter name=\"text\">a", opened + value + "\n<atem:parameter name=\"co",
                                       opened + value + "\n<atem:parameter name=\"count\">1", opened + value + "x"}) {
        check(!ended(written).first, "a call that ends elsewhere: " + written);
    }
    mg::CallStream named("edit", tools);
    check(named.feed("<atem:function_calls>\n<atem:invoke name=\"ot").empty() && !named.invocation(), "a name is not known before its end");
    check(named.feed("her\">\n<atem:para").empty() && named.invocation() == "other", "the name the body calls");
    if (g_failures == 0) { std::cout << "Muse call stream: ok\n"; }
    return g_failures == 0 ? 0 : 1;
}
