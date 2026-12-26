// A constrained call's arguments as a stream receives them (models/json_argument_stream.h): however the bytes arrive, the
// pieces join to the same text, each is valid UTF-8 that ends no escape halfway, and the whole is JSON a client can send back.

#include "models/json_argument_stream.h"
#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using infernix::models::JsonArgumentStream;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

// The text with `cuts` as the lengths of its pieces (the last one takes the rest).
std::string stream(const std::string& text, const std::vector<std::size_t>& cuts, bool& complete) {
    JsonArgumentStream s;
    std::string out;
    std::size_t at = 0;
    const auto take = [&](std::size_t n) {
        const std::string piece = s.feed(std::string_view(text).substr(at, n));
        at += std::min(n, text.size() - at);
        try {
            (void)nlohmann::json(piece).dump(); // an event of its own: valid UTF-8
        } catch (const nlohmann::json::exception&) { check(false, "a piece that is not UTF-8 of " + text); }
        std::size_t slashes = 0;
        while (slashes < piece.size() && piece[piece.size() - 1 - slashes] == '\\') { ++slashes; }
        check(slashes % 2 == 0, "a piece that ends inside an escape of " + text);
        out += piece;
    };
    for (const std::size_t n : cuts) { take(n); }
    take(text.size());
    complete = s.complete();
    return out;
}

void expect(const std::string& text, const std::string& want, bool closes = true) {
    bool complete = false;
    check(stream(text, {}, complete) == want && complete == closes, "whole: " + text + " gave " + stream(text, {}, complete));
    check(stream(text, std::vector<std::size_t>(text.size(), 1), complete) == want && complete == closes, "byte by byte: " + text);
    std::mt19937 rng(3);
    for (int i = 0; i < 50; ++i) {
        std::vector<std::size_t> cuts;
        for (int k = 0; k < 40; ++k) { cuts.push_back(rng() % 7); }
        check(stream(text, cuts, complete) == want && complete == closes, "in pieces: " + text);
    }
    if (closes) {
        check(infernix::text::json_object_text(want), "a client can send back " + want);
    }
}

} // namespace

int main() {
    expect("{}", "{}");
    expect(" \n\t{\"a\": 1}\n  ", "{\"a\": 1}");
    expect("{\"a\": [1, {\"b\": \"}]\\\"\"}], \"c\": \"x\\\\\"} ", "{\"a\": [1, {\"b\": \"}]\\\"\"}], \"c\": \"x\\\\\"}");
    expect("{\"text\": \"line\\nnext\\tCaf\xC3\xA9 \xF0\x9F\x98\x80\"}", "{\"text\": \"line\\nnext\\tCaf\xC3\xA9 \xF0\x9F\x98\x80\"}");
    expect("{\"e\": \"\\u00e9\\uD83D\\uDE00\\\\u12\"}", "{\"e\": \"\\u00e9\\uD83D\\uDE00\\\\u12\"}");
    // Escapes no client could send back: a high surrogate alone, before text, another escape, another high one, the end; a low one.
    expect("{\"e\": \"\\uD83D\"}", "{\"e\": \"\\ufffd\"}");
    expect("{\"e\": \"\\uD83Dx\\uD83D\\n\\uD83D\\u0041\"}", "{\"e\": \"\\ufffdx\\ufffd\\n\\ufffd\\u0041\"}");
    expect("{\"e\": \"\\uD83D\\uD83D\\uDE00\\uDE00\"}", "{\"e\": \"\\ufffd\\uD83D\\uDE00\\ufffd\"}");
    // A cut call: what is there, less what is not whole.
    expect("{\"a\": \"b", "{\"a\": \"b", false);
    expect("{\"a\": \"b\\", "{\"a\": \"b", false);
    expect("{\"a\": \"b\\uD83D", "{\"a\": \"b", false);
    expect("{\"a\": \"b\xC3", "{\"a\": \"b", false);

    const auto nested = [](std::size_t levels) { return "{\"a\":" + std::string(levels - 1, '[') + std::string(levels - 1, ']') + "}"; };
    expect(nested(infernix::text::kMaxJsonNesting), nested(infernix::text::kMaxJsonNesting));
    bool refused = false;
    try {
        bool complete = false;
        (void)stream(nested(infernix::text::kMaxJsonNesting + 1), {}, complete);
    } catch (const std::length_error&) { refused = true; }
    check(refused, "arguments past the nesting limit end the request");

    if (g_failures == 0) { std::cout << "JSON argument stream: ok\n"; }
    return g_failures == 0 ? 0 : 1;
}
