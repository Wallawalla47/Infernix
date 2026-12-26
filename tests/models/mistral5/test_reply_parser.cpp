// Mistral 5's reply parser (models/mistral5/frontend/reply_parser.h; design §15): channels, calls and fallbacks token
// by token, without a tokenizer (tokens are given as their kind and bytes). Each case is tagged `ref` when its expected
// result is the reference's (the fork's tests/parser/mistral literals: test_reasoning.py TR, test_tool_calls.py TT) or
// `dep` when it is one of Infernix's departures (§15's table). Every case also runs with its text tokens split into
// single bytes: the published deltas and calls must be identical (a reply does not depend on how text was tokenized).

#include "models/mistral5/frontend/reply_parser.h"

#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace m5 = infernix::models::mistral5;
using infernix::OutputChannel;
using infernix::ToolCallParseFallbackReason;
using Reason = ToolCallParseFallbackReason;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Tok {
    m5::ReplyToken kind;
    std::string bytes;
};

Tok T(std::string s) { return {m5::ReplyToken::Text, std::move(s)}; }
const Tok THINK{m5::ReplyToken::Think, "[THINK]"};
const Tok THINK_END{m5::ReplyToken::ThinkEnd, "[/THINK]"};
const Tok CALLS{m5::ReplyToken::ToolCalls, "[TOOL_CALLS]"};
const Tok ARGS{m5::ReplyToken::Args, "[ARGS]"};
const Tok EOS{m5::ReplyToken::Special, "</s>"};

struct Call {
    std::string name, arguments;
    bool operator==(const Call&) const = default;
};

struct Expect {
    std::string reasoning, content;
    std::vector<Call> calls;
    Reason reason   = Reason::None;
    bool recovered  = false;
};

struct Outcome {
    std::vector<infernix::OutputDelta> deltas;
    std::vector<Call> calls;
    infernix::ToolCallParseDiagnostics diagnostics;
};

// The constrained route's undeclared names: one the client can send back goes out as it is written; any other makes the call
// text, as on the free route, and nothing of it goes out as a call.
void test_constrained_names() {
    m5::ReplyRules rules;
    rules.calls = rules.any_name = rules.constrained = true;
    rules.names = {"a"};
    const auto published = [&](const std::string& name, bool ended) {
        m5::ReplyParser parser(std::make_shared<const m5::ReplyRules>(rules));
        m5::ReplyText out;
        for (const Tok& t : {CALLS, T(name), ARGS, T("{\"x\": 1}")}) { parser.step(t.kind, t.bytes, out); }
        parser.finish(out, ended);
        std::string text;
        for (const auto& delta : out.deltas) { text += delta.text; }
        return std::pair{text, std::pair{out.calls.size(), parser.calls().size()}};
    };
    const std::string known(128, 'n'), long_name(129, 'n');
    for (const bool ended : {true, false}) {
        for (const std::string& name : {std::string("a"), std::string("mcp__b"), known}) {
            check(published(name, ended) == std::pair{std::string(), std::pair{std::size_t{1}, std::size_t{1}}}, "a call to " + name.substr(0, 8) + " is one");
        }
        for (const std::string& name : {long_name, std::string("b.c")}) {
            check(published(name, ended) == std::pair{"[TOOL_CALLS]" + name + "[ARGS]{\"x\": 1}", std::pair{std::size_t{0}, std::size_t{0}}},
                  "a call the client could not send back is text");
        }
    }
    rules.any_name = false;
    check(published("b", true).second == std::pair{std::size_t{0}, std::size_t{0}}, "a call to an undeclared tool is text");
}

Outcome run(const m5::ReplyRules& rules, const std::vector<Tok>& tokens, bool bytewise, bool turn_ended = true) {
    m5::ReplyParser parser(std::make_shared<const m5::ReplyRules>(rules));
    m5::ReplyText out;
    for (const Tok& t : tokens) {
        if (bytewise && t.kind == m5::ReplyToken::Text && t.bytes.size() > 1) {
            for (const char c : t.bytes) { parser.step(t.kind, std::string_view(&c, 1), out); }
        } else {
            parser.step(t.kind, t.bytes, out);
        }
    }
    parser.finish(out, turn_ended);
    Outcome o{std::move(out.deltas), {}, parser.diagnostics()};
    for (const auto& c : parser.calls()) { o.calls.push_back({c.name, c.arguments_json}); }
    return o;
}

std::string channel_text(const Outcome& o, OutputChannel channel) {
    std::string s;
    for (const auto& d : o.deltas) {
        if (d.channel == channel) { s += d.text; }
    }
    return s;
}

void expect(const std::string& name, const m5::ReplyRules& rules, const std::vector<Tok>& tokens, const Expect& e) {
    const Outcome o = run(rules, tokens, false);
    const std::string reasoning = channel_text(o, OutputChannel::Reasoning);
    const std::string content   = channel_text(o, OutputChannel::Content);
    check(reasoning == e.reasoning, name + ": reasoning [" + reasoning + "], expected [" + e.reasoning + "]");
    check(content == e.content, name + ": content [" + content + "], expected [" + e.content + "]");
    std::string calls;
    for (const auto& c : o.calls) { calls += c.name + "(" + c.arguments + ") "; }
    check(o.calls == e.calls, name + ": calls " + calls);
    check(o.diagnostics.fallback_reason == e.reason,
          name + ": fallback reason " + infernix::tool_call_parse_fallback_reason_name(o.diagnostics.fallback_reason) +
              ", expected " + infernix::tool_call_parse_fallback_reason_name(e.reason));
    check(o.diagnostics.tolerant_recovered == e.recovered, name + ": tolerant_recovered");
    check(o.diagnostics.structured_call_count == e.calls.size(), name + ": structured_call_count");
    for (const auto& d : o.deltas) { check(!d.text.empty(), name + ": an empty delta"); }
    const Outcome b = run(rules, tokens, true);
    bool same = b.deltas.size() == o.deltas.size() && b.calls == o.calls && b.diagnostics == o.diagnostics;
    for (std::size_t i = 0; same && i < o.deltas.size(); ++i) {
        same = b.deltas[i].channel == o.deltas[i].channel && b.deltas[i].text == o.deltas[i].text;
    }
    check(same, name + ": byte-split text tokens give another reply");
}

} // namespace

int main() {
    test_constrained_names();
    m5::ReplyRules tools;
    tools.calls = true;
    tools.names = {"get_weather", "a", "b", "bash"};
    m5::ReplyRules tolerant = tools;
    tolerant.tolerant       = true;
    const m5::ReplyRules none; // no callable tools

    // Reasoning and content.
    expect("ref TR:186 think inside content", none, {T("Before\n"), THINK, T("r"), THINK_END, T("\nAfter")},
           {"r", "Before\n\nAfter"});
    expect("ref TR:156 reasoning open at the end", none, {THINK, T("r")}, {"r", ""});
    expect("ref TR:171 stray close absorbed", none, {THINK_END, T("This is the rest")}, {"", "This is the rest"});
    expect("ref reasoning's trailing whitespace dropped", none, {THINK, T("a  \n"), THINK_END, T("b")}, {"a", "b"});
    expect("ref reasoning blocks join", none, {THINK, T("a"), THINK_END, T("b"), THINK, T("c"), THINK_END, T("d")},
           {"ac", "bd"});
    expect("ref second [THINK] absorbed", none, {THINK, T("a"), THINK, T("b"), THINK_END}, {"ab", ""});
    expect("ref TR:260 [TOOL_CALLS] ends reasoning", tools,
           {THINK, T("r"), CALLS, T("get_weather"), ARGS, T("{\"city\": \"Paris\"}")},
           {"r", "", {{"get_weather", "{\"city\": \"Paris\"}"}}});
    expect("ref marker spellings in text tokens are text", none, {T("[THINK]x[/THINK][TOOL_CALLS]")},
           {"", "[THINK]x[/THINK][TOOL_CALLS]"});
    expect("ref [ARGS] in content is its spelling", none, {T("x"), ARGS, T("y")}, {"", "x[ARGS]y"});
    expect("ref TT:1326 EOS dropped", tools, {T("a"), EOS, THINK, T("r"), EOS, THINK_END, CALLS, T("a"), ARGS,
                                              T("{\"x\""), EOS, T(": 1}"), EOS},
           {"r", "a", {{"a", "{\"x\": 1}"}}});
    expect("ref content whitespace kept without calls", none, {T("Hello  ")}, {"", "Hello  "});
    expect("dep prompt-opened reasoning", [] {
        m5::ReplyRules r;
        r.reasoning_opened = true;
        return r;
    }(), {T("r"), THINK_END, T("c")}, {"r", "c"});
    expect("utf-8 split across tokens", none, {T("\xC3"), T("\xA9")}, {"", "\xC3\xA9"});
    expect("utf-8 cut at the end", none, {T("x\xC3")}, {"", "x\xEF\xBF\xBD"});
    expect("utf-8 cut by [THINK]", none, {T("x\xE2\x82"), THINK, T("r")}, {"r", "x\xEF\xBF\xBD"});

    // Calls.
    expect("ref TT:2830 parallel calls", tools,
           {CALLS, T("a"), ARGS, T("{\"x\": 1}"), CALLS, T("b"), ARGS, T("{\"y\": 2}")},
           {"", "", {{"a", "{\"x\": 1}"}, {"b", "{\"y\": 2}"}}});
    expect("ref TT:827 empty arguments", tools, {CALLS, T("a"), ARGS}, {"", "", {{"a", "{}"}}});
    expect("ref whitespace arguments", tools, {CALLS, T("a"), ARGS, T("  \n")}, {"", "", {{"a", "{}"}}});
    expect("ref name stripped", tools, {CALLS, T(" a "), ARGS, T("{}")}, {"", "", {{"a", "{}"}}});
    expect("ref arguments kept as written", tools, {CALLS, T("a"), ARGS, T(" {\"n\": 12345678901234567890} ")},
           {"", "", {{"a", "{\"n\": 12345678901234567890}"}}});
    expect("ref whitespace-only content before a call dropped", tools, {T("\n\n"), CALLS, T("a"), ARGS, T("{}")},
           {"", "", {{"a", "{}"}}});
    expect("ref content's trailing whitespace before a call dropped", tools,
           {T("Hello \n"), CALLS, T("a"), ARGS, T("{}")}, {"", "Hello", {{"a", "{}"}}});
    expect("ref Python whitespace (NBSP) before a call dropped", tools,
           {T("x\xC2\xA0"), CALLS, T("a"), ARGS, T("{}")}, {"", "x", {{"a", "{}"}}});
    expect("ref TT:785 tolerant: trailing text dropped", tolerant,
           {CALLS, T("get_weather"), ARGS, T("{\"city\": \"San Francisco\"}Estimating the weather...")},
           {"", "", {{"get_weather", "{\"city\": \"San Francisco\"}"}}, Reason::TruncatedTail, true});
    expect("dep TT:785 strict: trailing text makes the call text", tools,
           {CALLS, T("get_weather"), ARGS, T("{\"city\": \"San Francisco\"}Estimating the weather...")},
           {"", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"San Francisco\"}Estimating the weather...", {},
            Reason::TrailingContent});
    expect("ref TT:660 tolerant: name{json}", tolerant, {CALLS, T("get_weather{\"city\": \"Paris\"}")},
           {"", "", {{"get_weather", "{\"city\": \"Paris\"}"}}, Reason::None, true});
    expect("dep TT:660 strict: name{json} is text", tools, {CALLS, T("get_weather{\"city\": \"Paris\"}")},
           {"", "[TOOL_CALLS]get_weather{\"city\": \"Paris\"}", {}, Reason::MalformedStructure});
    expect("ref TT:827 tolerant: a name without [ARGS]", tolerant, {CALLS, T("a")},
           {"", "", {{"a", "{}"}}, Reason::None, true});
    expect("dep strict: a name without [ARGS] is text", tools, {CALLS, T("a")},
           {"", "[TOOL_CALLS]a", {}, Reason::MalformedStructure});
    expect("dep TT:872 invalid JSON is text", tolerant, {CALLS, T("a"), ARGS, T("{not valid json at all")},
           {"", "[TOOL_CALLS]a[ARGS]{not valid json at all", {}, Reason::MalformedStructure});
    expect("dep a non-object value is text", tolerant, {CALLS, T("a"), ARGS, T("[1]")},
           {"", "[TOOL_CALLS]a[ARGS][1]", {}, Reason::MalformedStructure});
    expect("dep TT:2936 a second name[ARGS] after one marker is text", tools,
           {CALLS, T("a"), ARGS, T("{\"x\":1}b"), ARGS, T("{\"y\":2}")},
           {"", "[TOOL_CALLS]a[ARGS]{\"x\":1}b[ARGS]{\"y\":2}", {}, Reason::MalformedStructure});
    expect("dep [TOOL_CALLS] twice: the empty call is text", tools, {CALLS, CALLS, T("a"), ARGS, T("{}")},
           {"", "[TOOL_CALLS]", {{"a", "{}"}}, Reason::InvalidToolName});
    expect("dep [THINK] inside a call makes it text", tools, {CALLS, T("a"), ARGS, T("{"), THINK, T("}")},
           {"", "[TOOL_CALLS]a[ARGS]{[THINK]}", {}, Reason::MalformedStructure});
    expect("dep an undeclared name is text", tools, {CALLS, T("zzz"), ARGS, T("{}")},
           {"", "[TOOL_CALLS]zzz[ARGS]{}", {}, Reason::UndeclaredTool});
    expect("dep a client keeping its own tools takes any name", [] {
        m5::ReplyRules r;
        r.calls    = true;
        r.any_name = true;
        return r;
    }(), {CALLS, T("zzz"), ARGS, T("{}")}, {"", "", {{"zzz", "{}"}}});
    {
        // A call that leaves out a property its tool requires is published as it is, and counted (IC-D327).
        m5::ReplyRules needs = tools;
        needs.required       = {{"bash", {"command"}}};
        const auto missing = [&](const char* name, const char* arguments) {
            const Outcome o = run(needs, {CALLS, T(name), ARGS, T(arguments)}, false);
            check(o.calls.size() == 1 && o.calls.front().arguments == arguments, "a call with a missing argument was changed");
            return o.diagnostics.required_arguments_missing;
        };
        for (const bool constrained : {false, true}) { // the grammar's calls go out as they are written
            needs.constrained = constrained;
            check(missing("bash", "{\"path\": \"a\"}") == 1, "a missing required argument was not counted");
            check(missing("bash", "{\"command\": \"ls\"}") == 0 && missing("a", "{}") == 0, "a whole call was counted as one with a missing argument");
        }
    }
    {
        // But for one the API would not take back, which would end the conversation at the next request.
        const m5::ReplyRules open{.calls = true, .any_name = true, .names = {"kept.name"}, .name_max_length = 12};
        for (const char* name : {"functions.a", "get weather", "caf\xC3\xA9", "mcp__a__b__cd"}) {
            expect(std::string("dep a name the API refuses is text: ") + name, open, {CALLS, T(name), ARGS, T("{}")},
                   {"", "[TOOL_CALLS]" + std::string(name) + "[ARGS]{}", {}, Reason::InvalidToolName});
        }
        for (const char* name : {"mcp__a__b-c1", "kept.name"}) {
            expect(std::string("dep a name the API takes, or a declared one: ") + name, open, {CALLS, T(name), ARGS, T("{}")}, {"", "", {{name, "{}"}}});
        }
    }
    expect("dep a fallback keeps the whitespace before it", tools, {T("Hi "), CALLS, T("bad"), ARGS, T("{")},
           {"", "Hi [TOOL_CALLS]bad[ARGS]{", {}, Reason::UndeclaredTool});
    expect("dep invalid UTF-8 in a name", tools, {CALLS, T("a\xFF"), ARGS, T("{}")},
           {"", "[TOOL_CALLS]a\xEF\xBF\xBD[ARGS]{}", {}, Reason::InvalidToolName});
    expect("dep without callable tools a call is text", none, {T("Hi "), CALLS, T("a"), ARGS, T("{}"), THINK, T("x")},
           {"", "Hi [TOOL_CALLS]a[ARGS]{}[THINK]x"});
    expect("a valid call then a text one", tools, {CALLS, T("a"), ARGS, T("{}"), CALLS, T("b"), ARGS, T("{x")},
           {"", "[TOOL_CALLS]b[ARGS]{x", {{"a", "{}"}}, Reason::MalformedStructure});

    // A turn cut by a limit or a cancellation: an open call is text, even a complete one; held text still publishes.
    {
        const Outcome cut = run(tools, {T("Hi "), CALLS, T("a"), ARGS, T("{\"x\": 1}")}, false, false);
        check(cut.calls.empty() && channel_text(cut, OutputChannel::Content) == "Hi [TOOL_CALLS]a[ARGS]{\"x\": 1}" &&
                  cut.diagnostics.fallback_reason == Reason::MalformedStructure,
              "dep a call cut by a limit is text");
        const Outcome reasoning = run(tools, {T("Hi "), THINK, T("r ")}, false, false);
        check(channel_text(reasoning, OutputChannel::Reasoning) == "r" &&
                  channel_text(reasoning, OutputChannel::Content) == "Hi ",
              "a limit in reasoning publishes held content");
    }

    // The helpers.
    check(m5::python_strip(" \t\xE3\x80\x80x y\xC2\x85\n") == "x y", "python_strip");
    check(m5::first_bracketed_value("{\"a\": \"}\\\"\"}tail") == 12, "first_bracketed_value over a string");
    check(m5::first_bracketed_value("{\"a\": [1, {}]} x") == 14, "first_bracketed_value nested");
    check(m5::first_bracketed_value("{\"a\": 1") == 0 && m5::first_bracketed_value("x{}") == 0,
          "first_bracketed_value without a closed value");

    if (g_failures != 0) {
        std::cerr << g_failures << " Mistral 5 reply parser checks failed\n";
        return 1;
    }
    std::cout << "Mistral 5 reply parser: every case, whole and byte-split\n";
    return 0;
}
