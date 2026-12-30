// Mistral 5's constrained route (models/mistral5/frontend/constraints.h) through the frontend and the output session on
// the checkpoint's tekken.json (CPU only): skips without INFERNIX_TEST_MISTRAL5_TEKKEN.
// 1. Walks: for each constrained turn (every content kind, the tool policies, a JSON answer beside tools, a thinking
//    budget, a prompt that left [THINK] open), seeded walks draw each token from its position's mask (</s>, the
//    markers and one-byte tokens favoured so that walks end), preview it and commit it. The session never refuses a
//    legal token, and a walk that ends at </s> publishes what the language says: the JSON answer parses with the
//    schema's required keys, the regex and choice texts match, the calls name callable tools with object arguments (a
//    strict tool's with its required keys), a required choice calls, none never does, parallel false calls once.
// 2. The framing: the first mask admits [THINK] and no other marker, and not </s> before an answer; inside a prompt-
//    opened [THINK] the first mask admits [/THINK] and not [THINK]; a token outside a mask is refused and the session
//    goes on from its committed state.
// 3. A strict tool's schema is held whole: numeric bounds, a oneOf, assertions that meet, references.
// 4. Refusals: custom stops, raw output, a regex answer beside tools, a named choice of an undeclared tool, a strict schema that
//    cannot be held.

#include "models/mistral5/frontend/frontend.h"
#include "models/mistral5/frontend/python_json.h"

#include "real_test_env.h"
#include "runtime/contract/execution.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace m5 = infernix::models::mistral5;
using infernix::FinishReason;
using infernix::OutputChannel;
using infernix::OutputConstraint;
using infernix::TokenId;
using infernix::ToolChoice;
using infernix::ToolChoiceMode;
using infernix::ToolConstraintMode;
using Json = nlohmann::json;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

bool throws(const std::function<void()>& body) {
    try {
        body();
    } catch (...) { return true; }
    return false;
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

struct Walk {
    std::string reasoning, content;
    std::vector<infernix::GeneratedToolCall> calls;
    std::vector<infernix::ToolCallDelta> steps; // the calls as a stream received them, one entry a call
    FinishReason finish = FinishReason::None;
    bool applied        = false;
};

struct Context {
    const m5::Frontend& frontend;
    const infernix::text::Tokenizer& tokenizer;
    m5::ChatTokens t;
    std::vector<TokenId> specials; // the four markers and </s>
    std::size_t words = 0;
};

std::vector<TokenId> legal_tokens(const std::vector<std::uint32_t>& mask) {
    std::vector<TokenId> out;
    for (std::size_t w = 0; w < mask.size(); ++w) {
        for (std::uint32_t bits = mask[w]; bits != 0; bits &= bits - 1) {
            out.push_back(static_cast<TokenId>(w * 32 + static_cast<std::size_t>(std::countr_zero(bits))));
        }
    }
    return out;
}

bool allowed(const std::vector<std::uint32_t>& mask, TokenId token) {
    return (mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::size_t>(token) % 32) & 1U) != 0;
}

// One walk to </s> or `limit` tokens; `first` checks the first mask.
Walk walk(Context& c, m5::OutputSession& session, std::mt19937& rng, std::size_t limit, const std::string& name,
          const std::function<void(const std::vector<std::uint32_t>&)>& first = {}) {
    Walk out;
    std::vector<std::uint32_t> mask(c.words);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (std::size_t step = 0; step < limit; ++step) {
        const std::uint64_t dead = session.grammar_masks({}, mask, {}).dead;
        check(dead == 0, name + ": a reachable position has no legal token");
        if (dead != 0) { break; }
        if (step == 0 && first) { first(mask); }
        const std::vector<TokenId> legal = legal_tokens(mask);
        std::vector<TokenId> special, single;
        for (const TokenId token : legal) {
            if (std::find(c.specials.begin(), c.specials.end(), token) != c.specials.end()) {
                special.push_back(token);
            } else if (c.tokenizer.decoded_token(token).bytes.size() == 1) {
                single.push_back(token);
            }
        }
        const double u = unit(rng);
        const std::vector<TokenId>& pool = u < 0.35 && !special.empty() ? special : u < 0.75 && !single.empty() ? single : legal;
        const TokenId token = pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(rng)];
        if (step % 5 == 3) { // a token outside the mask is refused, also inside a call; the session goes on from its committed state
            for (const TokenId candidate : {c.t.eos, c.t.think, c.t.tool_calls, c.t.args, TokenId{0}, TokenId{1000}}) {
                if (allowed(mask, candidate)) { continue; }
                bool refused = false;
                try {
                    (void)session.preview_model({&candidate, 1}, static_cast<std::uint32_t>(limit - step),
                                                FinishReason::OutputLimit);
                } catch (const infernix::runtime::RequestOutputError&) { refused = true; }
                check(refused, name + ": a token outside the mask is refused");
                session.discard_preview();
                break;
            }
        }
        const auto decision =
            session.preview_model({&token, 1}, static_cast<std::uint32_t>(limit - step), FinishReason::OutputLimit);
        const m5::PublishedOutput published = session.commit_preview();
        for (const auto& delta : published) {
            (delta.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
        }
        for (const auto& step : published.tool_calls()) {
            const bool opens = step.index == out.steps.size();
            check(opens ? !step.name.empty() : step.name.empty() && step.index + 1U == out.steps.size() && !out.steps.back().complete,
                  name + ": a call's steps come in order, the name first");
            check(!throws([&] { (void)Json(step.arguments).dump(); }), name + ": a step's arguments are whole characters");
            if (opens) {
                out.steps.push_back(step);
            } else if (!out.steps.empty()) {
                out.steps.back().arguments += step.arguments;
                out.steps.back().complete = step.complete;
            }
        }
        if (decision.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl) {
            const std::vector<TokenId> control(session.pending_control_tokens().begin(),
                                               session.pending_control_tokens().end());
            check(!throws([&] {
                      (void)session.preview_control(control, static_cast<std::uint32_t>(limit - step - 1));
                      (void)session.commit_preview();
                  }),
                  name + ": the thinking control is accepted");
            out.applied = true;
            continue;
        }
        if (decision.finish_reason != FinishReason::None) {
            out.finish = decision.finish_reason;
            break;
        }
    }
    out.calls = session.take_tool_calls();
    // A stream has every call the turn made, as it made it, and at most one more that the limit cut.
    check(out.steps.size() == out.calls.size() || (out.steps.size() == out.calls.size() + 1 && !out.steps.back().complete &&
                                                   out.finish != FinishReason::StopToken),
          name + ": the stream's calls are the turn's");
    for (std::size_t i = 0; i < std::min(out.calls.size(), out.steps.size()); ++i) {
        check(out.steps[i].complete && out.steps[i].name == out.calls[i].name && out.steps[i].arguments == out.calls[i].arguments_json,
              name + ": a call is what its steps say");
    }
    return out;
}

infernix::PromptInput question(const std::vector<std::string>& tools = {}) {
    infernix::PromptInput input;
    input.messages.push_back({.role = infernix::ChatRole::User, .parts = {{.text = "Answer as asked."}}});
    input.options.tool_jsons = tools;
    return input;
}

const std::string kWeather =
    R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"enum":["c","f"]}},"required":["city"]}}})";
const std::string kSearchStrict =
    R"({"type":"function","function":{"name":"search","strict":true,"parameters":{"type":"object","properties":{"q":{"type":"string"},"limit":{"type":"integer"}},"required":["q","limit"],"additionalProperties":false}}})";

void declared_names(const Context& c) {
    const std::string shared =
        R"({"type":"function","function":{"name":"draw","parameters":{"properties":{"x":{},"xy":{},"a\"b":{}}}}})";
    const std::string no_names = R"({"type":"function","function":{"name":"free"}})";
    const std::string same_keys =
        R"({"type":"function","function":{"name":"forecast","parameters":{"type":"object","properties":{"city":{},"unit":{}}}}})";
    auto lookup = kSearchStrict;
    lookup.replace(lookup.find("search"), 6, "lookup");
    auto input = question({kWeather, kSearchStrict, shared, no_names, same_keys, lookup});
    const auto open = c.frontend.prepare(input);
    input.options.declared_parameter_names = true;
    const auto limited = c.frontend.prepare(input);
    check(std::equal(open.token_ids().begin(), open.token_ids().end(),
                     limited.token_ids().begin(), limited.token_ids().end()), "name policy changed the prompt");

    const auto replay = [&](const auto& prompt, const std::string& tool, std::vector<std::string> args,
                            bool split, bool partial = false) {
        auto session = c.frontend.make_output_session(prompt, {}, {}, {}, {}, {.mode = ToolChoiceMode::Required});
        std::vector<TokenId> path;
        for (const auto& object : args) {
            path.push_back(c.t.tool_calls);
            const auto name = c.tokenizer.encode(tool, {.parse_added_tokens = false});
            path.insert(path.end(), name.begin(), name.end());
            path.push_back(c.t.args);
            if (split) {
                for (unsigned char b : object) {
                    const int token = c.tokenizer.byte_token_id(b);
                    if (token < 0) { throw std::runtime_error("missing raw Tekken byte"); }
                    path.push_back(token);
                }
            } else {
                const auto bytes = c.tokenizer.encode(object, {.parse_added_tokens = false});
                path.insert(path.end(), bytes.begin(), bytes.end());
            }
        }
        if (!partial) { path.push_back(c.t.eos); }
        std::vector<std::uint32_t> mask(c.words);
        for (TokenId token : path) {
            const auto dead = session.grammar_masks({}, mask, {}).dead;
            if (dead) { throw std::runtime_error("reachable declared-key dead end"); }
            const auto next = [&] { (void)session.preview_model({&token, 1}, 1024, FinishReason::OutputLimit); };
            if (!allowed(mask, token)) {
                check(throws(next), "declared-name mask and token acceptance disagree");
                session.discard_preview();
                return false;
            }
            next();
            session.discard_preview();
            next();
            (void)session.commit_preview();
        }
        return partial || session.take_tool_calls().size() == args.size();
    };

    const std::string nested = R"({"unit":{"city":[{"a":"},\"unit\""}]},"city":17})";
    const std::string unknown = R"({"other":true})";
    for (bool split : {false, true}) {
        check(replay(open, "get_weather", {unknown}, split), "open names rejected unknown parameter");
        check(!replay(limited, "get_weather", {unknown}, split), "unknown parameter passed declared policy");
        check(replay(limited, "get_weather", {nested, R"({"city":false})", "{}"}, split),
              "reversed, nested, optional or parallel parameters rejected");
        check(!replay(limited, "get_weather", {R"({"city":1,"city":2})"}, split), "repeated key accepted");
        check(!replay(limited, "get_weather", {R"({"city":1,"unit":2,)"}, split, true), "comma after last key");
        check(replay(limited, "forecast", {nested, nested}, split), "same-key tools shared a parameter cursor");
        check(!replay(limited, "forecast", {unknown}, split), "same-key tool admitted undeclared argument");
        check(replay(limited, "draw", {R"({"x":1,"xy":3,"a\"b":"ok"})"}, split), "shared key prefix");
        check(!replay(limited, "draw", {R"({"x":1,"x":2})"}, split), "repeated prefix key accepted");
        check(replay(limited, "free", {unknown}, split), "undeclared parameter set was closed");
        check(!replay(limited, "search", {R"({"q":false,"limit":3})"}, split), "strict schema weakened");
        check(replay(limited, "lookup", {R"({"q":"find","limit":3})", R"({"q":"more","limit":2})"}, split),
              "parallel calls to a second strict tool rejected");
        check(!replay(limited, "lookup", {R"({"q":false,"limit":3})"}, split), "second strict tool lost its type check");
    }
}

// Tools the client keeps undeclared (open_tool_names) can be called by any name; a declared strict one keeps its schema, and a
// choice that names tools, or none, admits no other. A JSON answer beside tools leaves the calls open in either constraint mode.
void open_names(const Context& c) {
    auto input        = question({kWeather, kSearchStrict});
    const auto closed = c.frontend.prepare(input);
    input.options.open_tool_names = true;
    const auto open               = c.frontend.prepare(input);
    const auto takes = [&](const auto& prompt, const ToolChoice& choice, const std::string& tool, const std::string& args,
                           const std::optional<OutputConstraint>& answer = {}) {
        auto session = c.frontend.make_output_session(prompt, {}, {}, {}, answer, choice);
        std::vector<TokenId> path{c.t.tool_calls};
        for (const TokenId id : c.tokenizer.encode(tool, {.parse_added_tokens = false})) { path.push_back(id); }
        path.push_back(c.t.args);
        for (const TokenId id : c.tokenizer.encode(args, {.parse_added_tokens = false})) { path.push_back(id); }
        path.push_back(c.t.eos);
        std::vector<std::uint32_t> mask(c.words);
        for (const TokenId token : path) {
            check(session.grammar_masks({}, mask, {}).dead == 0, "open names: a reachable dead end");
            if (!allowed(mask, token)) { return false; }
            (void)session.preview_model({&token, 1}, 1024, FinishReason::OutputLimit);
            (void)session.commit_preview();
        }
        const auto calls = session.take_tool_calls();
        return calls.size() == 1 && calls[0].name == tool;
    };
    const std::string any = R"({"anything":[1,{"b":null}]})", good = R"({"q":"x","limit":3})";
    for (const char* name : {"mcp__server__find", "searches", "sea", "get_weathe", "Bash"}) {
        check(takes(open, {}, name, any), std::string("an undeclared tool cannot be called: ") + name);
        check(!takes(closed, {}, name, any), std::string("a closed set admits another name: ") + name);
    }
    check(takes(open, {}, "get_weather", any) && takes(open, {}, "search", good), "a declared tool beside open names");
    check(!takes(open, {}, "search", any), "a strict tool lost its schema to an open name");
    check(takes(open, {.mode = ToolChoiceMode::Required}, "Bash", any), "a required call to an undeclared tool");
    check(!takes(open, {.allowed_names = std::vector<std::string>{"search"}}, "Bash", any), "a named choice called another tool");
    check(!takes(open, {.mode = ToolChoiceMode::None}, "Bash", any), "tool choice none called");
    const auto json = OutputConstraint::json_object();
    const ToolChoice automatic{.constraints = ToolConstraintMode::Automatic};
    check(takes(closed, automatic, "get_weather", any, json) && takes(open, automatic, "Bash", any, json),
          "a JSON answer took the calls away");
}

// A strict tool's whole schema is held, whatever its preparation has to reduce, also where the parameters lie behind a reference.
void strict_schemas(const Context& c) {
    const std::string held =
        R"({"type":"object","properties":{"size":{"type":"integer","minimum":1,"maximum":12},"mode":{"oneOf":[{"const":"fast"},{"type":"integer","minimum":100}]},)"
        R"("name":{"allOf":[{"type":"string","minLength":2},{"type":"string","maxLength":3}]},"unit":{"$ref":"#/$defs/unit","enum":["c"]}},)"
        R"("required":["size"],"additionalProperties":false,"$defs":{"unit":{"type":"string"}}})";
    const std::string behind =
        R"({"$ref":"#/$defs/set","$defs":{"set":{"type":"object","properties":{"id":{"type":"string"},"next":{"$ref":"#"}},"required":["id"],"additionalProperties":false}}})";
    const auto session = [&](const std::string& parameters) {
        const auto prompt = c.frontend.prepare(question({R"({"type":"function","function":{"name":"set","strict":true,"parameters":)" + parameters + "}}"}));
        return c.frontend.make_output_session(prompt, {}, {}, {}, {}, {.mode = ToolChoiceMode::Required});
    };
    const auto takes = [&](const std::string& parameters, const std::string& args) {
        try {
            auto s = session(parameters);
            std::vector<TokenId> path{c.t.tool_calls};
            for (const TokenId id : c.tokenizer.encode("set", {.parse_added_tokens = false})) { path.push_back(id); }
            path.push_back(c.t.args);
            for (const TokenId id : c.tokenizer.encode(args, {.parse_added_tokens = false})) { path.push_back(id); }
            path.push_back(c.t.eos);
            std::vector<std::uint32_t> mask(c.words);
            for (const TokenId token : path) {
                check(s.grammar_masks({}, mask, {}).dead == 0, "strict schemas: a reachable dead end");
                if (!allowed(mask, token)) { return false; }
                (void)s.preview_model({&token, 1}, 1024, FinishReason::OutputLimit);
                (void)s.commit_preview();
            }
            const auto calls = s.take_tool_calls();
            return calls.size() == 1 && calls[0].arguments_json == args;
        } catch (const infernix::RequestError& error) {
            std::cerr << error.what() << '\n';
            return false;
        }
    };
    check(takes(held, R"({"size":12,"mode":150,"name":"ab","unit":"c"})") && takes(held, R"({"size":1,"mode":"fast"})"), "a strict call within its bounds");
    for (const char* bad : {R"({"size":13})", R"({"size":0})", R"({"size":1,"mode":99})", R"({"size":1,"mode":"slow"})", R"({"size":1,"name":"a"})",
                            R"({"size":1,"name":"abcd"})", R"({"size":1,"unit":"d"})", R"({"mode":"fast"})"}) {
        check(!takes(held, bad), std::string("a strict call outside its schema: ") + bad);
    }
    check(takes(behind, R"({"id":"7","next":{"id":"8"}})") && !takes(behind, R"({"id":7})") && !takes(behind, R"({"id":"7","next":{}})"),
          "a strict call whose parameters lie behind a reference");
    const auto refused = [&](const std::string& parameters, infernix::RequestErrorKind kind) {
        try {
            (void)session(parameters);
        } catch (const infernix::RequestError& error) { return error.kind() == kind; }
        return false;
    };
    check(refused(R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]})", infernix::RequestErrorKind::InvalidToolConstraint) &&
              refused(R"({"type":"object","properties":{"a":{"type":"integer","multipleOf":2}}})", infernix::RequestErrorKind::UnsupportedJsonSchema),
          "a strict schema that cannot be held");
}

struct Case {
    std::string name;
    infernix::PromptInput input;
    std::optional<OutputConstraint> constraint;
    ToolChoice choice;
    infernix::ThinkingControlOptions thinking;
    std::function<bool(const Walk&)> valid;               // a finished walk's output
    std::function<void(const std::vector<std::uint32_t>&)> first; // the first mask
};

} // namespace

int main() {
    const char* tekken_path = ::infernix::test::test_env("INFERNIX_TEST_MISTRAL5_TEKKEN");
    if (tekken_path == nullptr || *tekken_path == '\0') {
        std::cout << "skip: INFERNIX_TEST_MISTRAL5_TEKKEN is not set\n";
        return 77;
    }
    try {
        const auto tokenizer = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            .tokenizer_json = read_file(tekken_path), .pipeline = infernix::text::TokenizerPipeline::Tekken});
        const m5::Frontend frontend({.tokenizer = tokenizer},
                                    {.max_context = 4096, .thinking_budget_message = "Done.", .grammar_cache_bytes = 64U << 20U});
        Context c{.frontend = frontend, .tokenizer = *tokenizer, .t = m5::ChatTokens::of(*tokenizer)};
        c.specials = {c.t.think, c.t.think_end, c.t.tool_calls, c.t.args, c.t.eos};
        c.words    = (tokenizer->vocab_size() + 31) / 32;
        declared_names(c);
        open_names(c);
        strict_schemas(c);
        const auto marker_free = [&](const std::vector<std::uint32_t>& mask, std::initializer_list<TokenId> except) {
            for (const TokenId m : {c.t.think, c.t.think_end, c.t.tool_calls, c.t.args, c.t.eos}) {
                if (allowed(mask, m) != (std::find(except.begin(), except.end(), m) != except.end())) { return false; }
            }
            return true;
        };
        // Python's json, as a client reads the answer: a JSON number past binary64's range is valid JSON (Python reads
        // it as inf), which nlohmann's parser refuses.
        const auto json_object = [](const std::string& text, std::initializer_list<const char*> keys) {
            try {
                const auto value = m5::python_json::loads(text);
                if (!value || value->kind != m5::python_json::Value::Kind::Object) { return false; }
                for (const char* key : keys) {
                    if (std::none_of(value->members.begin(), value->members.end(),
                                     [&](const auto& member) { return member.first == key; })) {
                        return false;
                    }
                }
                return true;
            } catch (...) { return false; }
        };
        const auto calls_ok = [&](const Walk& w, std::size_t min, std::size_t max) {
            if (w.calls.size() < min || w.calls.size() > max) { return false; }
            for (const auto& call : w.calls) {
                if (call.name == "search" ? !json_object(call.arguments_json, {"q", "limit"})
                    : call.name == "get_weather" ? !json_object(call.arguments_json, {})
                                                 : true) {
                    return false;
                }
                if (call.name != "search" && call.name != "get_weather") { return false; }
            }
            return true;
        };
        const std::string schema =
            R"({"type":"object","properties":{"answer":{"type":"string"},"n":{"type":"integer"}},"required":["answer","n"],"additionalProperties":false})";
        const ToolChoice automatic{.constraints = ToolConstraintMode::Automatic};
        std::vector<Case> cases;
        cases.push_back({.name = "json schema", .input = question(), .constraint = OutputConstraint::json_schema(schema),
                         .valid = [&](const Walk& w) { return json_object(w.content, {"answer", "n"}) && w.calls.empty(); },
                         .first = [&](const auto& mask) {
                             check(marker_free(mask, {c.t.think}), "json schema: the first mask admits [THINK] only of the "
                                                                   "markers, and not </s>");
                         }});
        cases.push_back({.name = "regex", .input = question(), .constraint = OutputConstraint::regex("(yes|no)-[0-9]{2}"),
                         .valid = [](const Walk& w) { return std::regex_match(w.content, std::regex("(yes|no)-[0-9]{2}")); }});
        cases.push_back({.name = "choice", .input = question(), .constraint = OutputConstraint::choice({"red", "green"}),
                         .valid = [](const Walk& w) { return w.content == "red" || w.content == "green"; }});
        cases.push_back({.name = "required", .input = question({kWeather, kSearchStrict}),
                         .choice = {.mode = ToolChoiceMode::Required},
                         .valid = [&](const Walk& w) { return calls_ok(w, 1, 99) && w.content.empty(); }});
        cases.push_back({.name = "named strict, one call", .input = question({kWeather, kSearchStrict}),
                         .choice = {.mode = ToolChoiceMode::Required, .allowed_names = std::vector<std::string>{"search"},
                                    .parallel = false},
                         .valid = [&](const Walk& w) { return calls_ok(w, 1, 1) && w.calls[0].name == "search"; }});
        cases.push_back({.name = "none (Basic)", .input = question({kWeather}), .choice = {.mode = ToolChoiceMode::None},
                         .valid = [](const Walk& w) { return w.calls.empty(); }});
        cases.push_back({.name = "auto (Basic)", .input = question({kWeather, kSearchStrict}),
                         .valid = [&](const Walk& w) { return calls_ok(w, 0, 99); }});
        cases.push_back({.name = "json answer or calls", .input = question({kWeather}),
                         .constraint = OutputConstraint::json_schema(schema),
                         .valid = [&](const Walk& w) {
                             return w.calls.empty() ? json_object(w.content, {"answer", "n"}) : calls_ok(w, 1, 99);
                         }});
        cases.push_back({.name = "json under a thinking budget", .input = question(),
                         .constraint = OutputConstraint::json_object(), .thinking = {.budget = 3U},
                         .valid = [&](const Walk& w) { return json_object(w.content, {}); }});
        {
            infernix::PromptInput opened = question();
            opened.messages.push_back({.role = infernix::ChatRole::Assistant, .reasoning_content = "thinking so far"});
            opened.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
            cases.push_back({.name = "prompt-opened [THINK]", .input = std::move(opened),
                             .constraint = OutputConstraint::choice({"red", "green"}),
                             .valid = [](const Walk& w) { return w.content == "red" || w.content == "green"; },
                             .first = [&](const auto& mask) {
                                 check(marker_free(mask, {c.t.think_end}), "prompt-opened [THINK]: the first mask admits "
                                                                           "[/THINK] only of the markers");
                             }});
        }

        std::mt19937 rng(20261218);
        for (const Case& k : cases) {
            const auto prompt = frontend.prepare(k.input);
            std::size_t finished = 0;
            for (int seed = 0; seed < 6; ++seed) {
                auto session = frontend.make_output_session(prompt, {}, {}, k.thinking, k.constraint, k.choice);
                const Walk w = walk(c, session, rng, 600, k.name, seed == 0 ? k.first : nullptr);
                if (w.finish != FinishReason::StopToken) { continue; }
                ++finished;
                check(k.valid(w), k.name + ": a finished walk's output (content " + Json(w.content).dump() + ", " +
                                      std::to_string(w.calls.size()) + " calls)");
                if (k.thinking.budget) { check(w.applied || w.reasoning.empty(), k.name + ": the budget's control"); }
            }
            check(finished > 0, k.name + ": no walk reached </s>");
            std::cout << k.name << ": " << finished << " of 6 walks finished\n";
        }

        // Refusals.
        const auto refused = [&](const std::string& what, const std::function<void()>& body) {
            check(throws(body), what + " is refused");
        };
        const auto plain = frontend.prepare(question({kWeather}));
        refused("a custom stop beside a constraint", [&] {
            (void)frontend.make_output_session(plain, {.strings = {{.text = "x"}}}, {}, {}, OutputConstraint::json_object(),
                                               automatic);
        });
        refused("raw output beside a constraint", [&] {
            (void)frontend.make_output_session(plain, {}, {.raw = true}, {}, OutputConstraint::json_object(), automatic);
        });
        refused("a regex answer beside tools", [&] {
            (void)frontend.make_output_session(plain, {}, {}, {}, OutputConstraint::regex("a"),
                                               {.mode = ToolChoiceMode::Required});
        });
        refused("a named choice of an undeclared tool", [&] {
            (void)frontend.make_output_session(plain, {}, {}, {}, {},
                                               {.allowed_names = std::vector<std::string>{"nope"}});
        });
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " Mistral 5 constraint checks failed\n";
        return 1;
    }
    std::cout << "Mistral 5 constrained route: walks valid, framing, refusals\n";
    return 0;
}
