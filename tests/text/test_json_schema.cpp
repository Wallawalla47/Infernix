#include "text/grammar.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using Json       = nlohmann::ordered_json;
using Constraint = infernix::OutputConstraint;

infernix::text::GrammarCompiler make_compiler() {
    std::vector<std::string> vocabulary;
    for (int i = 0; i < 256; ++i) vocabulary.emplace_back(1, static_cast<char>(i));
    vocabulary.emplace_back();
    return {std::move(vocabulary), {256}, 4 * 1024 * 1024};
}

bool accepts(infernix::text::GrammarCompiler& compiler, const Constraint& constraint,
             const std::string& candidate) {
    auto matcher = compiler.compile(constraint, {}, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    const auto allows = [&](int token) {
        return matcher->masks({}, words) == 0 && (words[token / 32] & (1u << (token % 32)));
    };
    for (unsigned char byte : candidate) {
        if (!allows(byte)) return false;
        matcher->accept(byte);
        matcher->confirm();
    }
    return allows(256);
}

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void length_boundaries(infernix::text::GrammarCompiler& compiler) {
    for (int upper : {0, 1, 127, 128, 129, 200}) {
        for (int lower : {0, upper}) {
            auto schema = Json{{"type", "string"}, {"minLength", lower}, {"maxLength", upper}};
            const auto constraint = Constraint::json_schema(schema.dump());
            for (int count : {std::max(0, upper - 1), upper, upper + 1}) {
                const bool expected = lower <= count && count <= upper;
                check(accepts(compiler, constraint, Json(std::string(count, 'a')).dump()) ==
                          expected,
                      "bounded JSON string accepted the wrong length");
            }
            if (upper == 0) continue;
            for (const auto& last :
                 std::vector<std::string>{"你", "😀", "\n", "\"", "\\", std::string(1, '\0')}) {
                const std::string prefix(upper - 1, 'a');
                check(accepts(compiler, constraint, Json(prefix + last).dump()),
                      "last JSON scalar did not fit its length budget");
                check(!accepts(compiler, constraint, Json(prefix + last + "a").dump()),
                      "JSON escape or UTF-8 exceeded its length budget");
            }
        }
    }
    const auto minimum = Constraint::json_schema(R"({"type":"string","minLength":129})");
    check(!accepts(compiler, minimum, Json(std::string(128, 'a')).dump()) &&
              accepts(compiler, minimum, Json(std::string(200, 'a')).dump()),
          "unbounded JSON length lost its minimum");

    const auto shared = Constraint::json_schema(R"({"type":"object","properties":{
        "a":{"type":"string","minLength":1,"maxLength":2},
        "b":{"type":"string","minLength":3,"maxLength":4}},
        "required":["a","b"],"additionalProperties":false})");
    check(accepts(compiler, shared, R"({"a":"你","b":"a\nb"})") &&
              !accepts(compiler, shared, R"({"a":"abc","b":"abc"})") &&
              !accepts(compiler, shared, R"({"a":"a","b":"ab"})"),
          "shared JSON scalar rules confused field length bounds");
}

// DR-120 (a percent-encoded local reference), DR-188 (whole-number bounds written 2.0) and DR-943 (a bare oneOf of
// provably disjoint arms).
void reference_bound_and_oneof_fixes(infernix::text::GrammarCompiler& compiler) {
    const auto schema = [](const std::string& text) { return Constraint::json_schema(text); };
    // A definition whose name holds a space, a literal percent sign and a non-ASCII letter.
    const auto encoded = schema(
        std::string(R"({"$defs":{"a b":{"type":"integer"},"50%":{"type":"boolean"},")") + "\xC3\xA9" + R"(":{"type":"string","maxLength":2}},)"
        R"("type":"object","properties":{"x":{"$ref":"#/$defs/a%20b"},"y":{"$ref":"#/$defs/50%25"},)"
        R"("z":{"$ref":"#/$defs/%C3%A9"}},"required":["x","y","z"],"additionalProperties":false})");
    check(accepts(compiler, encoded, R"({"x":1,"y":true,"z":"ab"})"),
          "a percent-encoded local reference did not resolve");
    check(!accepts(compiler, encoded, R"({"x":"1","y":true,"z":"ab"})"),
          "a percent-encoded local reference lost its target's type");
    check(!accepts(compiler, encoded, R"({"x":1,"y":true,"z":"abc"})"),
          "a percent-encoded non-ASCII reference lost its target's bound");
    try {
        (void)compiler.compile(schema(R"({"$defs":{"a":true},"$ref":"#/$defs/a%2"})"), {}, {});
        check(false, "a malformed percent-escape in a reference was accepted");
    } catch (const infernix::RequestError&) {}

    const auto whole = schema(R"({"type":"array","items":{"type":"string","minLength":1.0,"maxLength":2.0},"minItems":0.0,"maxItems":2.0})");
    check(accepts(compiler, whole, R"(["a","bc"])") && !accepts(compiler, whole, R"(["a","b","c"])") &&
              !accepts(compiler, whole, R"([""])") && !accepts(compiler, whole, R"(["abc"])"),
          "whole-number length bounds written with a fraction were not honoured");
    for (const char* bad : {R"({"type":"string","maxLength":2.5})", R"({"type":"string","maxLength":-1.0})"}) {
        try {
            (void)compiler.compile(schema(bad), {}, {});
            check(false, "a fractional or negative length bound was accepted");
        } catch (const infernix::RequestError&) {}
    }

    // DR-696: a checked key within the budget is remembered; one larger than the whole budget never is.
    int runs = 0;
    const std::string small(1024, 'k'), huge(5u << 20, 'h');
    for (int i = 0; i < 2; ++i) compiler.checked(small, [&] { ++runs; });
    check(runs == 1, "a checked key was not remembered");
    runs = 0;
    for (int i = 0; i < 2; ++i) compiler.checked(huge, [&] { ++runs; });
    check(runs == 2, "a checked key larger than the byte budget was retained");

    const auto disjoint = schema(R"({"oneOf":[{"type":"string","maxLength":3},{"type":"null"}]})");
    check(accepts(compiler, disjoint, R"("abc")") && accepts(compiler, disjoint, "null") &&
              !accepts(compiler, disjoint, R"("abcd")") && !accepts(compiler, disjoint, "1"),
          "a oneOf of a bounded string and null was refused or mis-bounded");
}

// IC-D15: an optional property, an additional one or a repeated item that admits no value is no alternative: no text the
// masks allow leads to a state that nothing but blanks can follow. Walks every allowed byte of a small alphabet to a fixed depth.
void no_dead_ends(infernix::text::GrammarCompiler& compiler) {
    const std::string alphabet = "{}[]\",: abct1";
    const auto walk = [&](const char* source, std::string_view goal) {
        const auto visit = [&](auto&& self, const std::string& prefix, int depth) -> void {
            auto here = compiler.compile(Constraint::json_schema(source), {}, {});
            std::vector<std::uint32_t> words(here->mask_words());
            for (const char byte : prefix) {
                here->accept(static_cast<unsigned char>(byte));
                here->confirm();
            }
            // Blanks alone are a dead end too: the value they stand before can never be written.
            bool goes_on = here->masks({}, words) == 0;
            if (goes_on) {
                for (const char blank : std::string_view(" \n\r\t")) { words[blank / 32] &= ~(1U << (blank % 32)); }
                goes_on = std::any_of(words.begin(), words.end(), [](std::uint32_t word) { return word != 0; });
            }
            if (!goes_on) { throw std::runtime_error("no value can follow " + prefix + " under " + source); }
            if (depth == 0) { return; }
            const std::vector<std::uint32_t> allowed = words;
            for (const unsigned char byte : alphabet) {
                if (byte != ' ' && (allowed[byte / 32] >> (byte % 32) & 1U) != 0) { self(self, prefix + static_cast<char>(byte), depth - 1); }
            }
        };
        visit(visit, "{", 7);
        check(accepts(compiler, Constraint::json_schema(source), std::string(goal)), "a schema with a dead alternative lost its values");
    };
    walk(R"({"type":"object","properties":{"a":{"type":"integer"},"b":false},"additionalProperties":false})", R"({"a":1})");
    walk(R"({"type":"object","properties":{"b":false,"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})", R"({"a":1})");
    walk(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string","minLength":2,"maxLength":1}},"additionalProperties":false})",
         R"({"a":1})");
    walk(R"({"allOf":[{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false},{"properties":{"b":{"type":"string"}}}]})",
         R"({"a":1})");
    walk(R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"string","minLength":2,"maxLength":1}})",
         R"({"a":1})");
    walk(R"({"type":"object","properties":{"a":{"type":"object","properties":{"b":false},"additionalProperties":false}},"additionalProperties":false})",
         R"({"a":{}})");
}

void dense_length_masks() {
    std::vector<std::string> vocabulary{"\"", "a\"", "aa\"", "aaaa\"", "\"a"};
    for (char a = 'a'; a <= 'z'; ++a)
        for (char b = 'a'; b <= 'z'; ++b)
            for (char c = 'a'; c <= 'z'; ++c) vocabulary.push_back(std::string{a, b, c});
    const int eos = static_cast<int>(vocabulary.size());
    vocabulary.emplace_back();
    infernix::text::GrammarCompiler compiler(vocabulary, {eos}, 8 * 1024 * 1024);
    const auto constraint =
        Constraint::json_schema(R"({"type":"string","minLength":127,"maxLength":129})");
    for (int consumed : {0, 126, 127, 128, 129}) {
        auto session = compiler.compile(constraint, {}, "\"" + std::string(consumed, 'a'));
        std::vector<std::uint32_t> words(session->mask_words());
        check(session->masks({}, words) == 0, "length mask reached a dead end");
        for (int token = 0; token <= eos; ++token) {
            bool expected = token >= 5 && token < eos && consumed + 3 <= 129;
            if (token < 4) {
                const int length = consumed + static_cast<int>(vocabulary[token].size()) - 1;
                expected         = length >= 127 && length <= 129;
            }
            check(bool(words[token / 32] & (1u << (token % 32))) == expected,
                  "dense JSON mask differs from independent length bounds");
        }
    }
}

void contracts(infernix::text::GrammarCompiler& compiler) {
    auto object = Constraint::json_object();
    for (const std::string text : {"{}", R"({"x":[1,true,null,{"y":"你好"}]})"})
        check(accepts(compiler, object, text), "JSON object rejected valid content");
    for (const std::string text : {"[]", "1", "{}{}", R"({"x":})"})
        check(!accepts(compiler, object, text), "JSON object admitted invalid content");
    // The layout a model writes on its own: with only compact JSON admitted, Qwen3.8 without thinking
    // closed the first key empty (`{"":"ok"}`, NInfer #392). Whitespace runs are bounded at 32.
    const std::string pretty = "{\n  \"status\": \"ok\",\n  \"list\": [\n    1,\n    2\n  ]\n}";
    check(accepts(compiler, object, pretty), "JSON object rejected pretty-printed content");
    check(accepts(compiler, object, "{" + std::string(32, ' ') + "\"x\":1}"),
          "JSON object rejected a 32-character whitespace run");
    check(!accepts(compiler, object, "{" + std::string(33, ' ') + "\"x\":1}"),
          "JSON object admitted an unbounded whitespace run");
    auto schema = Constraint::json_schema(
        R"({"type":"object","properties":{"description":{"const":"first"},"second":{"const":{"description":"second"}}},"required":["description","second"],"additionalProperties":false})");
    check(accepts(compiler, schema, R"({"description":"first","second":{"description":"second"}})"),
          "annotation-named properties were lost");
    check(!accepts(compiler, schema, R"({"description":"first","second":{"description":"first"}})"),
          "literal data was aliased in schema cache");
    // An object or array const/enum admits the same bounded formatting whitespace as the rest of
    // the document; its scalars, keys and member order stay verbatim.
    check(accepts(compiler, schema,
                  "{\n  \"description\": \"first\",\n  \"second\": {\n    \"description\": \"second\"\n  }\n}"),
          "an object const forced compact JSON inside a pretty-printed document");
    check(!accepts(compiler, schema,
                   "{\"description\":\"first\",\"second\":{\"description\" : \"sec ond\"}}"),
          "an object const admitted whitespace inside a string literal");
    check(!accepts(compiler, schema,
                   "{\"description\":\"first\",\"second\":{" + std::string(33, ' ') +
                       "\"description\":\"second\"}}"),
          "an object const admitted an unbounded whitespace run");
    const auto literals = Constraint::json_schema(
        R"({"type":"object","properties":{"point":{"enum":[[1,2],{"x":[]},"[1,2]"]}},"required":["point"],"additionalProperties":false})");
    for (const std::string text :
         {R"({"point":[1,2]})", "{\"point\": [\n    1,\n    2\n  ]}", "{\"point\": { \"x\": [ ] }}",
          R"({"point":"[1,2]"})"})
        check(accepts(compiler, literals, text), "a formatted enum container was rejected");
    for (const std::string text : {"{\"point\":[1 ,2 ,]}", "{\"point\":[12]}", "{\"point\":\"[1, 2]\"}",
                                   "{\"point\":[ 1.0 ,2]}"})
        check(!accepts(compiler, literals, text), "an enum container admitted a different value");
    auto length = Constraint::json_schema(R"({"type":"string","minLength":1,"maxLength":1})");
    for (const std::string value :
         std::vector<std::string>{"你", "😀", "\n", "\t", std::string(1, '\0'), "\"", "\\"})
        check(accepts(compiler, length, Json(value).dump()),
              "JSON character length/encoding mismatch");
    check(!accepts(compiler, length, Json("ab").dump()), "string length was ignored");
    auto pattern = Constraint::json_schema(R"({"type":"string","pattern":"p"})");
    check(accepts(compiler, pattern, "\"apple\""), "pattern must use search semantics");
    check(!accepts(compiler, pattern, "\"absent\""), "pattern admitted a nonmatching string");
    const auto dot = Constraint::json_schema(R"({"type":"string","pattern":"^a.b$"})");
    for (const std::string separator : {"\n", "\r", "\u2028", "\u2029"})
        check(!accepts(compiler, dot, Json("a" + separator + "b").dump()),
              "ECMAScript dot admitted a line terminator");
    // References shared by allOf branches (audit 2026-11-17 SV-02): d_i is allOf of two references to d_{i+1}, 40
    // deep, d_40 a string. Each reference expands once per conjunction, not once per path (2^40): the schema compiles
    // at once and means "a string".
    Json defs = Json::object();
    for (int i = 0; i < 40; ++i) {
        const std::string next = "#/$defs/d" + std::to_string(i + 1);
        defs["d" + std::to_string(i)] = {{"allOf", Json::array({Json{{"$ref", next}}, Json{{"$ref", next}}})}};
    }
    defs["d40"]         = {{"type", "string"}};
    const auto started  = std::chrono::steady_clock::now();
    const auto shared   = Constraint::json_schema(Json{{"$defs", defs}, {"$ref", "#/$defs/d0"}}.dump());
    const bool admitted = accepts(compiler, shared, "\"ok\"") && !accepts(compiler, shared, "1");
    check(admitted && std::chrono::steady_clock::now() - started < std::chrono::seconds(10),
          "allOf branches sharing references expanded once per path");
    // A part's own reference is on its target's path, not its allOf siblings': naming the same definition beside
    // it (directly or through an alias) is a repeated conjunct, and only a reference reached from its own target is
    // a cycle.
    const Json number = {{"type", "integer"}, {"minimum", 2}};
    for (const Json& root :
         {Json{{"$ref", "#/$defs/n"}, {"allOf", Json::array({Json{{"$ref", "#/$defs/n"}}})}},
          Json{{"$ref", "#/$defs/n"}, {"allOf", Json::array({Json{{"$ref", "#/$defs/alias"}}})}}}) {
        Json document     = root;
        document["$defs"] = {{"n", number}, {"alias", {{"$ref", "#/$defs/n"}}}};
        const auto repeated = Constraint::json_schema(document.dump());
        check(accepts(compiler, repeated, "3") && !accepts(compiler, repeated, "1"),
              "a reference repeated beside itself in allOf was refused as a cycle");
    }
    const auto cyclic = Constraint::json_schema(
        R"({"$defs":{"a":{"allOf":[{"$ref":"#/$defs/a"}]}},"$ref":"#/$defs/a"})");
    bool refused = false;
    try {
        (void)accepts(compiler, cyclic, "1");
    } catch (const infernix::RequestError&) { refused = true; }
    check(refused, "a reference reached from its own target was not refused as a cycle");
}
} // namespace

int main(int argc, char** argv) {
    try {
        auto compiler = make_compiler();
        if (argc == 2 && std::string_view(argv[1]) == "--probe") {
            std::string line;
            while (std::getline(std::cin, line)) {
                Json response;
                try {
                    const auto input = Json::parse(line);
                    const auto constraint =
                        input.value("json_object", false)
                            ? Constraint::json_object()
                            : Constraint::json_schema(
                                  input.contains("schema_source")
                                      ? input["schema_source"].get<std::string>()
                                      : input.at("schema").dump());
                    auto session         = compiler.compile(constraint, {}, {});
                    response["accepted"] = Json::array();
                    for (const auto& text : input.at("candidates"))
                        response["accepted"].push_back(
                            accepts(compiler, constraint, text.get<std::string>()));
                } catch (const infernix::RequestError& error) {
                    response = {{"error", error.what()},
                                {"kind", static_cast<int>(error.kind())},
                                {"pointer", error.pointer()}};
                } catch (const std::exception& error) { response = {{"error", error.what()}}; }
                std::cout << response.dump() << std::endl;
            }
        } else {
            contracts(compiler);
            length_boundaries(compiler);
            reference_bound_and_oneof_fixes(compiler);
            no_dead_ends(compiler);
            dense_length_masks();
            std::cout << "JSON/schema CPU contracts passed\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
