// Inkling 2's turn grammar validates a supplied JSON answer schema under every tool policy (RX-424), on a synthetic
// vocabulary (CPU only, no artifact): a required (or named) tool choice never answers, yet an invalid schema is still the
// request's error, the same one auto reports; a valid schema is accepted under each policy. The policy selection: open tool names
// admit calls to any other name, and a JSON answer beside tools leaves the calls open in either constraint mode. A strict call's
// arguments come in the order of their names, and its schema may refer to parts of itself.

#include "models/inkling2/frontend/constraints.h"

#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace ink = infernix::models::inkling2;
using infernix::OutputConstraint;
using infernix::RequestError;
using infernix::RequestErrorKind;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Outcome {
    bool refused = false;
    RequestErrorKind kind{};
    std::string pointer;
};

Outcome compile(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers,
                const OutputConstraint& answer, bool required) {
    ink::ToolPolicy policy;
    policy.required = required;
    ink::DeclaredTool tool;
    tool.name = "lookup";
    policy.tools.push_back(tool);
    Outcome outcome;
    try {
        (void)ink::compile_turn_grammar(compiler, markers, answer, &policy,
                                        infernix::text::GrammarCompiler::Compile::Now);
    } catch (const RequestError& error) {
        outcome = {true, error.kind(), error.pointer()};
    }
    return outcome;
}

// Whether the turn's grammar takes `text`, its markers written as single letters after a backslash.
bool takes(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers, const ink::ToolPolicy& policy,
           const std::optional<OutputConstraint>& answer, const std::string& text) {
    const auto session = ink::compile_turn_grammar(compiler, markers, answer, &policy, infernix::text::GrammarCompiler::Compile::Now);
    std::vector<std::int32_t> tokens;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '\\') { tokens.push_back(static_cast<unsigned char>(text[i])); continue; }
        switch (text[++i]) {
        case 'm': tokens.push_back(markers.message_model); break;
        case 'c': tokens.push_back(markers.tool_call); break;
        case 'e': tokens.push_back(markers.end_message); break;
        default: tokens.push_back('\\'); tokens.push_back(static_cast<unsigned char>(text[i])); break;
        }
    }
    tokens.push_back(markers.end_of_turn);
    std::vector<std::uint32_t> words(session->mask_words());
    for (const std::int32_t token : tokens) {
        if (session->masks({}, words) != 0 || (words[token / 32] >> (token % 32) & 1U) == 0) { return false; }
        session->accept(token);
        session->confirm();
    }
    return true;
}

void open_names(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers) {
    ink::ToolNames declared;
    declared.declared = {"look", "lookup"};
    declared.tools.push_back({.name = "look"});
    declared.tools.push_back({.name = "lookup", .strict = true, .declaration_index = 1});
    declared.tools.back().parameters = R"({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false})";
    const auto call = [](const std::string& name, const std::string& args, const std::string& header = {}) {
        return "\\m" + header + "\\c{\"name\": \"" + name + "\", \"args\": " + args + "}\\e";
    };
    const infernix::ToolChoice basic, automatic{.constraints = infernix::ToolConstraintMode::Automatic};
    const auto closed = ink::select_tool_policy(&declared, basic, false);
    declared.open     = true;
    const auto open   = ink::select_tool_policy(&declared, basic, false);
    check(closed && !closed->open && open && open->open, "the policies");
    const std::string any = R"({"q": [1, {"b": null}]})";
    for (const char* name : {"mcp__a__b", "loo", "looks", "lookups", "x"}) {
        check(takes(compiler, markers, *open, {}, call(name, any)) && takes(compiler, markers, *open, {}, call(name, any, name)),
              std::string("an undeclared tool cannot be called: ") + name);
        check(!takes(compiler, markers, *closed, {}, call(name, any)), std::string("a closed set admits another name: ") + name);
    }
    check(takes(compiler, markers, *open, {}, call("look", any)) && takes(compiler, markers, *open, {}, call("lookup", R"({"n": 3})")),
          "a declared tool beside open names");
    check(!takes(compiler, markers, *open, {}, call("lookup", any)), "a strict tool lost its schema to an open name");
    check(!takes(compiler, markers, *open, {}, call("", any)) && !takes(compiler, markers, *open, {}, call("a b", any)), "a malformed name");
    infernix::ToolChoice named;
    named.allowed_names = std::vector<std::string>{"look"};
    infernix::ToolChoice never;
    never.mode = infernix::ToolChoiceMode::None;
    check(!ink::select_tool_policy(&declared, named, false)->open && !ink::select_tool_policy(&declared, never, false)->open,
          "a choice that names tools, or none, leaves no open name");
    declared.open = false;
    declared.tools.pop_back(); // the strict one, whose calls no mode leaves free
    check(!ink::select_tool_policy(&declared, automatic, false), "free calls without a constrained answer");
    const auto beside = ink::select_tool_policy(&declared, automatic, true);
    check(beside && takes(compiler, markers, *beside, OutputConstraint::json_object(), call("look", any)),
          "a JSON answer took the calls away");
}

// The chat template writes a call's arguments sorted by name, so a strict call is generated that way: all that is required, what is
// optional or not, and inside a value the schema's own order.
void argument_order(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers) {
    ink::ToolPolicy policy;
    policy.tools.push_back({.name = "search", .strict = true});
    policy.tools.back().parameters =
        R"({"type":"object","properties":{"q":{"type":"string"},"limit":{"type":"integer"},"Zone":{"type":"object","properties":{"to":{"type":"integer"},)"
        R"("from":{"type":"integer"}},"required":["to","from"],"additionalProperties":false},"page":{"type":"integer"}},"required":["q","limit"],"additionalProperties":false})";
    const auto called = [&](const std::string& args) {
        return takes(compiler, markers, policy, {}, "\\m\\c{\"name\":\"search\",\"args\":" + args + "}\\e");
    };
    check(called(R"({"Zone":{"to":2,"from":1},"limit":5,"page":3,"q":"x"})") && called(R"({"limit":5,"page":3,"q":"x"})") && called(R"({"limit":5,"q":"x"})"),
          "a strict call in the order of its arguments' names");
    check(!called(R"({"q":"x","limit":5})") && !called(R"({"limit":5,"q":"x","Zone":{"to":2,"from":1}})"), "a strict call in another order");
    check(!called(R"({"Zone":{"from":1,"to":2},"limit":5,"q":"x"})"), "a value's members out of the schema's order");
    check(!called(R"({"q":"x"})") && !called(R"({"limit":5})") && !called(R"({"limit":5,"other":1,"q":"x"})"), "a strict call lost its schema");
}

// Whether a strict tool of these parameters may be called with `args`; a tool that is refused prints why.
bool strict_call(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers, const std::string& parameters, const std::string& args) {
    ink::ToolPolicy policy;
    policy.tools.push_back({.name = "set", .strict = true});
    policy.tools.back().parameters = parameters;
    try {
        return takes(compiler, markers, policy, {}, "\\m\\c{\"name\":\"set\",\"args\":" + args + "}\\e");
    } catch (const RequestError& error) {
        std::cerr << error.what() << '\n';
        return false;
    }
}

// The schema lies inside the call's own, so its references are to be read from its place there: definitions, recursive ones too, and the
// parameters themselves.
void references(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers) {
    const std::string defined =
        R"({"type":"object","properties":{"unit":{"$ref":"#/$defs/unit"},"at":{"anyOf":[{"$ref":"#/definitions/place"},{"type":"null"}]},)"
        R"("all":{"type":"array","items":{"$ref":"#/$defs/unit"}}},"required":["unit"],"additionalProperties":false,)"
        R"("$defs":{"unit":{"type":"string","enum":["c","f"]}},"definitions":{"place":{"type":"object","properties":{"x":{"type":"integer"},)"
        R"("in":{"$ref":"#/definitions/place"}},"required":["x"],"additionalProperties":false}}})";
    const auto by_name = [&](const std::string& args) { return strict_call(compiler, markers, defined, args); };
    check(by_name(R"({"unit":"c"})") && by_name(R"({"all":["f","c"],"at":{"x":1,"in":{"x":2,"in":{"x":3}}},"unit":"f"})") && by_name(R"({"at":null,"unit":"c"})"),
          "a strict call through definitions");
    check(!by_name(R"({"unit":"k"})") && !by_name(R"({"all":["k"],"unit":"c"})") && !by_name(R"({"at":{"x":"1"},"unit":"c"})") &&
              !by_name(R"({"at":{"x":1,"in":{"y":2}},"unit":"c"})") && !by_name(R"({"at":{"in":{"x":1}},"unit":"c"})"),
          "a strict call outside its definitions");
    const std::string itself =
        R"({"type":"object","properties":{"n":{"type":"integer"},"next":{"$ref":"#"},"twin":{"$ref":"#/properties/n"}},"required":["n"],"additionalProperties":false})";
    const auto nested = [&](const std::string& args) { return strict_call(compiler, markers, itself, args); };
    check(nested(R"({"n":1,"next":{"n":2,"next":{"n":3}},"twin":4})"), "a strict call that holds its own parameters");
    check(!nested(R"({"n":1,"next":{"name":"set","args":{"n":2}}})") && !nested(R"({"n":1,"next":{}})") && !nested(R"({"n":1,"twin":"set"})"),
          "a reference to the parameters led to the call");
}

// A strict tool's whole schema is held, whatever its preparation has to reduce: numeric bounds, a oneOf, assertions that meet, references,
// also where the parameters lie behind one, whose names are then sorted all the same. A schema that cannot be held is refused.
void reduced_schemas(infernix::text::GrammarCompiler& compiler, const ink::OutputMarkers& markers) {
    const std::string held =
        R"({"type":"object","properties":{"size":{"type":"integer","minimum":1,"maximum":12},"mode":{"oneOf":[{"const":"fast"},{"type":"integer","minimum":100}]},)"
        R"("name":{"allOf":[{"type":"string","minLength":2},{"type":"string","maxLength":3}]},"unit":{"$ref":"#/$defs/unit","enum":["c"]}},)"
        R"("required":["size"],"additionalProperties":false,"$defs":{"unit":{"type":"string"}}})";
    const auto takes_held = [&](const std::string& args) { return strict_call(compiler, markers, held, args); };
    check(takes_held(R"({"mode":150,"name":"ab","size":12,"unit":"c"})") && takes_held(R"({"mode":"fast","size":1})"), "a strict call within its bounds");
    for (const char* bad : {R"({"size":13})", R"({"size":0})", R"({"mode":99,"size":1})", R"({"mode":"slow","size":1})", R"({"name":"a","size":1})",
                            R"({"name":"abcd","size":1})", R"({"size":1,"unit":"d"})", R"({"mode":"fast"})"}) {
        check(!takes_held(bad), std::string("a strict call outside its schema: ") + bad);
    }
    const std::string behind =
        R"({"$ref":"#/$defs/find","$defs":{"find":{"type":"object","properties":{"q":{"type":"string"},"limit":{"type":"integer","minimum":1},)"
        R"("next":{"$ref":"#/$defs/find"}},"required":["q","limit"],"additionalProperties":false}}})";
    const auto takes_behind = [&](const std::string& args) { return strict_call(compiler, markers, behind, args); };
    check(takes_behind(R"({"limit":5,"q":"x"})") && takes_behind(R"({"limit":5,"next":{"q":"y","limit":6},"q":"x"})"), "a strict call behind a reference");
    check(!takes_behind(R"({"q":"x","limit":5})") && !takes_behind(R"({"limit":0,"q":"x"})") && !takes_behind(R"({"limit":5,"next":{"q":"y","limit":0},"q":"x"})"),
          "a strict call behind a reference lost its order or its bounds");
    const auto refused = [&](const std::string& parameters, RequestErrorKind kind) {
        ink::ToolPolicy policy;
        policy.tools.push_back({.name = "set", .strict = true});
        policy.tools.back().parameters = parameters;
        try {
            (void)ink::compile_turn_grammar(compiler, markers, {}, &policy, infernix::text::GrammarCompiler::Compile::Now);
        } catch (const RequestError& error) { return error.kind() == kind; }
        return false;
    };
    check(refused(R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]})", RequestErrorKind::InvalidToolConstraint) &&
              refused(R"({"type":"object","properties":{"a":{"type":"integer","multipleOf":2}}})", RequestErrorKind::UnsupportedJsonSchema),
          "a strict schema that cannot be held");
}

} // namespace

int main() {
    try {
        // Bytes 0..127, then the seven markers (0xFF spelled, as make_grammar_compiler does) and the stop token.
        std::vector<std::string> vocabulary;
        for (int byte = 0; byte < 128; ++byte) { vocabulary.emplace_back(1, static_cast<char>(byte)); }
        ink::OutputMarkers markers;
        markers.message_model = 128;
        markers.thinking      = 129;
        markers.content       = {130, 131, 132};
        markers.tool_call     = 133;
        markers.end_message   = 134;
        markers.end_of_turn   = 135;
        for (int id = 128; id < 135; ++id) { vocabulary.emplace_back("\xff"); }
        vocabulary.emplace_back(); // the stop token
        infernix::text::GrammarCompiler compiler(std::move(vocabulary), {135}, 4 * 1024 * 1024,
                                                 ink::grammar_markers(markers));

        const auto invalid = OutputConstraint::json_schema(R"({"type":"bogus"})");
        const auto valid   = OutputConstraint::json_schema(R"({"type":"object","properties":{"a":{"type":"integer"}}})");

        const Outcome auto_invalid = compile(compiler, markers, invalid, false);
        check(auto_invalid.refused && auto_invalid.pointer == "/type", "auto: an invalid answer schema is refused at /type");
        const Outcome required_invalid = compile(compiler, markers, invalid, true);
        check(required_invalid.refused, "required: an invalid answer schema is refused");
        check(required_invalid.kind == auto_invalid.kind && required_invalid.pointer == auto_invalid.pointer,
              "required: the refusal is auto's (same kind and location)");
        // Refused again, not cached as a pass.
        check(compile(compiler, markers, invalid, true).refused, "required: the refusal repeats");

        check(!compile(compiler, markers, valid, false).refused, "auto: a valid schema compiles");
        check(!compile(compiler, markers, valid, true).refused, "required: a valid schema compiles");
        // After a valid schema's grammar is cached for the same tools, an invalid one is still checked: the cached
        // grammar is keyed by the schema, which a required turn never uses but still validates.
        const auto other_invalid = OutputConstraint::json_schema(R"({"type":"object","properties":{"a":{"type":"bogus"}}})");
        const Outcome after_valid = compile(compiler, markers, other_invalid, true);
        check(after_valid.refused && after_valid.pointer == "/properties/a/type",
              "required: an invalid schema after a cached valid one is refused at its own location");
        open_names(compiler, markers);
        argument_order(compiler, markers);
        references(compiler, markers);
        reduced_schemas(compiler, markers);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures == 0) { std::cout << "inkling2 constraints schema: ok\n"; }
    return failures == 0 ? 0 : 1;
}
