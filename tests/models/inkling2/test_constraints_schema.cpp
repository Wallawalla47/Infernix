// Inkling 2's turn grammar validates a supplied JSON answer schema under every tool policy (RX-424), on a synthetic
// vocabulary (CPU only, no artifact): a required (or named) tool choice never answers, yet an invalid schema is still the
// request's error, the same one auto reports; a valid schema is accepted under each policy.

#include "models/inkling2/frontend/constraints.h"

#include <iostream>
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
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures == 0) { std::cout << "inkling2 constraints schema: ok\n"; }
    return failures == 0 ? 0 : 1;
}
