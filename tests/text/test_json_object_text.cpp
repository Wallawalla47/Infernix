// text::json_object_text (src/text/json_input.h): one JSON object by RFC 8259's syntax alone, with numbers of any size
// kept as written and escapes that must be Unicode scalar values (RX-51), and its decoded member names.

#include "text/json_input.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

} // namespace

int main() {
    using infernix::text::json_object_text;
    // Accepted: numbers a DOM rounds or refuses, nesting, whitespace, valid escapes and UTF-8.
    for (const std::string text :
         {R"({})", R"( {"x":42} )", R"({"x":18446744073709551617})", R"({"x":1e400,"y":-0.0,"z":1E-400})",
          R"({"x":[1,2.5,{"y":null}],"t":true,"f":false})", "{\n\t\"x\" : \"a\\nb\"\r\n}",
          R"({"s":"😀 é \"\\\/\b\f\n\r\t"})", "{\"s\":\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\"}"}) {
        expect(json_object_text(text), "refused " + text);
    }
    // Refused: not one object, bad numbers, lone surrogates, bad escapes, control characters, bad UTF-8.
    for (const std::string text :
         {R"([])", R"("x")", R"(42)", R"({"x":1} {})", R"({"x":01})", R"({"x":1.})", R"({"x":.5})", R"({"x":1e})",
          R"({"x":+1})", R"({"x":-})", R"({"s":"\uD800"})", R"({"s":"\uDC00"})", R"({"s":"\uD800A"})",
          R"({"s":"\x"})", R"({"s":"\u12G4"})", "{\"s\":\"a\tb\"}", "{\"s\":\"\xC0\xAF\"}", "{\"s\":\"\xED\xA0\x80\"}",
          "{\"s\":\"\xF4\x90\x80\x80\"}", R"({"x":1,})", R"({"x" 1})", R"({x:1})", R"({"x":tru})", R"({"x":1)"}) {
        expect(!json_object_text(text), "accepted " + text);
    }
    std::string deep(256, '[');
    expect(json_object_text("{\"x\":" + std::string(255, '[') + std::string(255, ']') + "}"),
           "refused 256 levels of nesting");
    expect(!json_object_text("{\"x\":" + deep + std::string(256, ']') + "}"), "accepted 257 levels of nesting");
    // Member names, decoded, in order, outer object only (a repeated one repeats).
    std::vector<std::string> keys;
    expect(json_object_text(R"({"b":1,"aé":{"inner":2},"b":3,"x":1e400})", &keys) &&
               keys == std::vector<std::string>{"b", "a\xC3\xA9", "b", "x"},
           "member names were not the decoded outer ones in order");
    if (failures == 0) { std::cout << "json_object_text passed\n"; }
    return failures == 0 ? 0 : 1;
}
