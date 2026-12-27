// The guard on a tool call that never ends (models/call_loop.h): the three replies that ran to 64,000 tokens on 25 and 26 December 2026
// fire, in a small part of that; code, prose, tables and long runs that end do not; the drafts never move it.
#include "models/call_loop.h"

#include <functional>
#include <iostream>
#include <string>

namespace {

using namespace infernix::models;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

// The tokens (of `width` bytes) after which the guard fires on `text`; 0: never.
std::size_t fires(const std::string& text, std::size_t width) {
    CallLoopGuard guard;
    std::size_t tokens = 0;
    for (std::size_t at = 0; at < text.size(); at += width) {
        guard.read(std::string_view(text).substr(at, width));
        ++tokens;
        if (guard.detected()) { return tokens; }
    }
    return 0;
}

std::size_t answer_fires(const std::string& text, std::size_t width) {
    JsonAnswerLoopGuard guard;
    for (std::size_t at = 0; at < text.size(); at += width) {
        guard.read(std::string_view(text).substr(at, width));
        if (guard.detected()) { return at / width + 1; }
    }
    return 0;
}

std::string repeated(std::size_t times, const std::function<std::string(std::size_t)>& passage) {
    std::string out;
    for (std::size_t i = 0; i < times; ++i) { out += passage(i); }
    return out;
}

// A passage of code of `lines` lines, every one different.
std::string code(std::size_t lines, unsigned seed) {
    static constexpr const char* words[] = {"state", "phase", "confirm", "actions", "stop", "server", "lock", "until", "reset", "record", "line"};
    unsigned x = seed;
    const auto next = [&] { x = x * 1103515245U + 12345U; return words[(x >> 16) % 11]; };
    return repeated(lines, [&](std::size_t) { return std::string("    if (") + next() + "_ != " + next() + ") { " + next() + "_." + next() + "(); }\n"; });
}

} // namespace

int main() {
    // The recorded ones: Mistral 5 Nano behind an open quote, Muse Glimmer rewriting one stretch of a file, and counting in a parameter
    // it had made up.
    const std::string opening = R"({"todos": [{"description": "Inspect eval coordinator", "todos: []}, {":", " }]})";
    const std::size_t brace   = fires(opening + repeated(64000, [](std::size_t) { return " }"; }), 2);
    check(brace != 0 && brace <= 4608, "the repeated brace: " + std::to_string(brace));
    const std::string stretch = code(24, 5);
    const std::size_t file    = fires(code(200, 1) + repeated(100, [&](std::size_t) { return stretch; }), 4);
    check(stretch.size() < 2048 && file != 0 && file <= (code(200, 1).size() + 8192 + 2 * 2048) / 4, "the repeated functions: " + std::to_string(file));
    const std::size_t counted = fires(repeated(8000, [](std::size_t i) { return "Emit. " + std::to_string(i) + ". ...\n\npwd. "; }), 3);
    check(counted != 0 && counted <= 16896, "the counting loop: " + std::to_string(counted));

    // What a call may well write.
    check(fires(code(4000, 9), 4) == 0, "a long file");
    check(fires(repeated(2000, [](std::size_t i) { return code(1, static_cast<unsigned>(i)) + "\n"; }), 4) == 0, "similar lines");
    check(fires(std::string(8000, '0'), 4) == 0 && fires(code(50, 2) + std::string(6000, '=') + code(500, 3), 4) == 0, "a long run that ends");
    check(fires(repeated(1024, [](std::size_t i) { return "0." + std::to_string(1000 + i * 7 % 9000) + "f, "; }), 3) == 0, "a table of 1,024 numbers");
    check(fires(repeated(3, [](std::size_t) { return code(300, 4); }), 4) == 0, "one file written three times");

    check(!repeats_at_end("abababa", 8) && repeats_at_end("xabababab", 8) && !repeats_at_end("abcabcab", 8) && !repeats_at_end("", 0), "the measure");
    // A JSON answer: inside an open string only, whose quotes may be escaped; rows that repeat are the model's own choice.
    const auto words = [](std::size_t times) { return repeated(times, [](std::size_t) { return std::string("lorem \\\"ipsum\\\" "); }); };
    const std::size_t string = answer_fires("{\"a\": \"x\", \"text\": \"" + words(4000), 4);
    check(string != 0 && string <= 2560, "a JSON string that repeats itself: " + std::to_string(string));
    check(answer_fires("[" + repeated(8000, [](std::size_t) { return std::string("{\"x\": \"0\", \"y\": \"0\"}, "); }), 4) == 0 &&
              answer_fires("[" + repeated(20000, [](std::size_t) { return std::string("0, "); }), 3) == 0,
          "rows of a JSON answer that repeat");
    const auto rows = repeated(8000, [](std::size_t i) { return std::to_string(i % 97) + "." + std::to_string(i * 7919 % 1000) + "," + std::to_string(i % 89) + "\\n"; });
    check(fires(rows, 4) != 0 && answer_fires("{\"csv\": \"" + rows, 4) == 0, "a long table of numbers in one string");
    check(answer_fires("{\"a\": \"" + words(300) + "\", \"b\": \"" + words(300) + "\"}", 4) == 0, "two strings that end, each repeating for a while");
    check(answer_fires("{\"a\": \"" + code(4000, 9) + "\"}", 4) == 0, "a long string");

    if (failures != 0) { return 1; }
    std::cout << "call loop guard: ok\n";
    return 0;
}
