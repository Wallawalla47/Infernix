#include "models/qwen3_5/frontend/tool_contract.h"
#include "models/qwen3_5/frontend/tool_grammar.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
namespace frontend = infernix::models::qwen3_5::frontend;
using Json         = nlohmann::ordered_json;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

// Byte tokens 0-255, EOS 256, the model's `<tool_call>` token and its `</think>` token.
constexpr std::int32_t kEos      = 256;
constexpr std::int32_t kToolCall = 257;
constexpr std::int32_t kThinkEnd = 258;

infernix::text::GrammarCompiler compiler() {
    std::vector<std::string> tokens;
    for (int i = 0; i < 256; ++i) tokens.emplace_back(1, static_cast<char>(i));
    tokens.emplace_back();
    tokens.emplace_back(frontend::kToolCallOpen);
    tokens.emplace_back("</think>");
    return {std::move(tokens), {kEos}, 32 * 1024 * 1024};
}

// The offsets of the `<tool_call>` spellings in generated text: the model writes each as its token.
std::vector<std::size_t> openers(std::string_view text) {
    std::vector<std::size_t> found;
    for (auto at = text.find(frontend::kToolCallOpen); at != std::string_view::npos;
         at = text.find(frontend::kToolCallOpen, at + 1))
        found.push_back(at);
    return found;
}

// The tokens of generated text: each `<tool_call>` spelling as the model's token unless `spelled`,
// every other byte as its byte token.
std::vector<std::int32_t> tokens(std::string_view text, bool spelled = false) {
    std::vector<std::int32_t> result;
    for (std::size_t at = 0; at < text.size();) {
        if (!spelled && text.substr(at).starts_with(frontend::kToolCallOpen)) {
            result.push_back(kToolCall);
            at += frontend::kToolCallOpen.size();
        } else {
            result.push_back(static_cast<unsigned char>(text[at++]));
        }
    }
    return result;
}

// Feeds bytes [begin, begin + size) of generated text, with the `<tool_call>` tokens starting there.
std::string feed(frontend::ToolCallOutputDecoder& decoder, std::string_view text,
                 std::size_t begin = 0, std::size_t size = std::string_view::npos) {
    const auto piece = text.substr(begin, size);
    std::vector<std::size_t> starts;
    for (const auto at : openers(text))
        if (at >= begin && at - begin < piece.size()) starts.push_back(at - begin);
    return decoder.feed({piece, starts});
}

auto contract(const Json& schema, bool strict, infernix::ToolChoice choice = {}) {
    std::vector<std::string> definitions{
        Json{{"type", "function"},
             {"function", {{"name", "call"}, {"parameters", schema}, {"strict", strict}}}}
            .dump()};
    return frontend::select_tool_call_contract(
        frontend::build_tool_call_output_contract(definitions), choice);
}

bool accepts_tokens(infernix::text::GrammarCompiler& compiler,
                    const frontend::ToolCallOutputContract& contract,
                    const std::vector<std::int32_t>& value) {
    auto matcher = frontend::compile_tool_grammar(compiler, contract, kToolCall, {}, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    for (const std::int32_t token : value) {
        if (matcher->masks({}, words) || !(words[token / 32] & (1u << (token % 32)))) return false;
        matcher->accept(token);
        matcher->confirm();
    }
    return matcher->masks({}, words) == 0 && (words[kEos / 32] & (1u << (kEos % 32)));
}

bool accepts(infernix::text::GrammarCompiler& compiler,
             const frontend::ToolCallOutputContract& contract, std::string_view value) {
    return accepts_tokens(compiler, contract, tokens(value));
}

std::string call(std::string_view value, std::string_view name = "call") {
    return "<tool_call>\n<function=" + std::string(name) + ">\n<parameter=x>\n" +
           std::string(value) + "\n</parameter>\n</function>\n</tool_call>";
}

Json schema(const Json& value) {
    return {{"type", "object"},
            {"properties", {{"x", value}}},
            {"required", {"x"}},
            {"additionalProperties", false}};
}

void basic_contracts(infernix::text::GrammarCompiler& compiled) {
    const Json source{
        {"type", "object"},
        {"properties", {{"a", {{"type", "string"}}}, {"b", {{"type", "integer"}, {"minimum", 5}}}}},
        {"required", {"a", "b"}},
        {"additionalProperties", true}};
    const auto basic = contract(source, false);
    require(basic->constrained, "ordinary tools did not enable basic constraints");
    const std::string reordered =
        "<tool_call>\n<function=call>\n<parameter=b>\n1\n</parameter>\n"
        "<parameter=a>\n007\n</parameter>\n<parameter=extra-key.键>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>";
    require(accepts(compiled, *basic, reordered),
            "basic closed or reordered an open parameter list");
    frontend::ToolCallOutputDecoder decoded(basic, 64);
    (void)feed(decoded, reordered);
    const auto arguments = Json::parse(decoded.finish().tool_calls.at(0).arguments_json);
    require(arguments == Json{{"b", 1}, {"a", "007"}, {"extra-key.键", true}},
            "non-strict value normalization changed");
    require(accepts(compiled, *basic, "An ordinary answer."), "default auto forced a call");
    require(
        !accepts(compiled, *basic, "<tool_call>\n<function=missing>\n</function>\n</tool_call>"),
        "default auto admitted an undeclared function");

    for (const Json& complex :
         {Json{{"anyOf", {{{"type", "object"}}, {{"type", "object"}, {"required", {"x"}}}}}},
          Json{{"$ref", "https://example.test/schema"}},
          Json{{"type", "object"}, {"patternProperties", {{".*", {{"type", "string"}}}}}},
          schema({{"type", {"string", "null"}}, {"format", "uri"}})}) {
        const auto bound = contract(complex, false);
        require(accepts(compiled, *bound, call("hello")),
                "non-strict schema reached strict validation or closed the parameter list");
    }

    // A call names each parameter once (the grammar's companion), so a streamed call never repeats a
    // key; a name extending a used one, and the same name in the next call, stay open.
    const auto integer      = contract(schema({{"type", "integer"}}), false);
    const std::string first = "<tool_call>\n<function=call>\n<parameter=x>\n1\n</parameter>\n";
    require(!accepts(compiled, *integer, first + "<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>"),
            "basic arguments admitted a repeated parameter name");
    require(accepts(compiled, *integer,
                    first + "<parameter=xy>\n2\n</parameter>\n</function>\n</tool_call>\n" + call("3")),
            "the parameter-name rule refused a new name or the next call's");
    {
        // Lookahead through a draft that repeats the name masks the `>` that would complete it and
        // leaves the session where it was; accepting that `>` is refused.
        auto matcher = frontend::compile_tool_grammar(compiled, *integer, kToolCall, {}, {});
        for (const std::int32_t token : tokens(first + "<parameter=")) {
            matcher->accept(token);
            matcher->confirm();
        }
        const std::vector<std::int32_t> drafts{'x', '>'};
        std::vector<std::uint32_t> words(3 * matcher->mask_words());
        (void)matcher->masks(drafts, words);
        const auto after_x = std::span(words).subspan(matcher->mask_words(), matcher->mask_words());
        require((after_x['>' / 32] & (1u << ('>' % 32))) == 0 && (after_x['y' / 32] & (1u << ('y' % 32))) != 0,
                "lookahead did not mask the repeated name's end");
        std::vector<std::uint32_t> now(matcher->mask_words());
        (void)matcher->masks({}, now);
        require((now['x' / 32] & (1u << ('x' % 32))) != 0, "lookahead moved the companion's state");
        matcher->accept('x');
        bool refused = false;
        try {
            matcher->accept('>');
        } catch (const std::logic_error&) { refused = true; }
        require(refused, "a repeated parameter name was accepted");
        matcher->discard();
    }

    // These requests share the same compiled envelope but have different value normalization.
    const auto string = contract(schema({{"type", "string"}}), false);
    for (const auto& bound : {integer, string}) {
        require(accepts(compiled, *bound, call("7")),
                "shared basic grammar changed with value types");
        frontend::ToolCallOutputDecoder decoder(bound, 64);
        (void)feed(decoder, call("7"));
        const auto args = Json::parse(decoder.finish().tool_calls.at(0).arguments_json);
        require(args["x"] == (bound == string ? Json("7") : Json(7)),
                "compiled grammar leaked another request's argument types");
    }

    const auto two = reordered + "\n" + call("later");
    for (std::size_t cut = 0; cut < two.size(); ++cut) {
        frontend::ToolCallOutputDecoder decoder(basic, 64);
        // The engine reports where a token starts even when the cut falls inside its bytes.
        (void)feed(decoder, two, 0, cut);
        const auto result = decoder.finish(infernix::FinishReason::OutputLimit);
        require(result.tool_calls.size() == (cut >= reordered.size() ? 1 : 0),
                "non-strict truncation lost a completed call");
    }
    infernix::ToolChoice automatic;
    automatic.constraints = infernix::ToolConstraintMode::Automatic;
    require(!contract(source, false, automatic)->constrained,
            "explicit auto ignored the free route");
    automatic.mode = infernix::ToolChoiceMode::Required;
    require(contract(source, false, automatic)->constrained, "auto relaxed a required choice");
    require(contract(schema({{"type", "integer"}}), true, automatic)->constrained,
            "auto relaxed strict arguments");
}

void selected_contracts(infernix::text::GrammarCompiler& compiled) {
    const auto parameters = schema({{"type", "integer"}, {"minimum", 2}, {"maximum", 3}});
    std::vector<std::string> definitions;
    for (const char* name : {"strict", "loose", "excluded"}) {
        definitions.push_back(
            Json{{"type", "function"},
                 {"function",
                  {{"name", name},
                   {"parameters",
                    std::string_view(name) == "excluded" ? Json{{"type", "object"}} : parameters},
                   {"strict", std::string_view(name) != "loose"}}}}
                .dump());
    }
    const auto declarations = frontend::build_tool_call_output_contract(definitions);
    infernix::ToolChoice choice;
    choice.constraints   = infernix::ToolConstraintMode::Automatic;
    choice.allowed_names = std::vector<std::string>{"strict", "loose"};
    const auto selected  = frontend::select_tool_call_contract(declarations, choice);
    require(accepts(compiled, *selected, "ordinary answer"), "selection forced an auto call");
    require(!accepts(compiled, *selected, call("wrong", "strict")),
            "non-strict sibling relaxed strict values");
    require(!accepts(compiled, *selected, call("2", "excluded")),
            "selection admitted an excluded function");
    const auto mixed = call("2", "strict") + "\n" + call("wrong", "loose");
    require(accepts(compiled, *selected, mixed), "mixed strict/non-strict calls rejected");
    frontend::ToolCallOutputDecoder decoder(selected, 64);
    (void)feed(decoder, mixed);
    const auto calls = decoder.finish().tool_calls;
    require(calls.size() == 2 && Json::parse(calls[0].arguments_json)["x"] == 2 &&
                Json::parse(calls[1].arguments_json)["x"] == "wrong",
            "selected tools used another function's argument codec");

    choice.allowed_names = std::vector<std::string>{"loose"};
    choice.mode          = infernix::ToolChoiceMode::Required;
    choice.parallel      = false;
    const auto single    = frontend::select_tool_call_contract(declarations, choice);
    require(accepts(compiled, *single, call("wrong", "loose")) &&
                !accepts(compiled, *single, call("2", "strict")) &&
                !accepts(compiled, *single, "ordinary answer"),
            "reselecting declarations lost the required function policy");
    for (const auto& names : {std::vector<std::string>{}, std::vector<std::string>{"missing"}}) {
        choice.allowed_names = names;
        bool rejected        = false;
        try {
            (void)frontend::select_tool_call_contract(declarations, choice);
        } catch (const infernix::RequestError&) { rejected = true; }
        require(rejected, "required selection accepted an empty or unknown function set");
    }
}

// A `<tool_call>` token inside Markdown code of an auto answer is a quoted example on the constrained
// route as on the free one (Strata measured 9 of 9 such examples run as calls before): the grammar
// stays in the answer's text there, so the answer goes on, and the decoder publishes the token's
// spelling as content, at every chunking. A call outside code still opens, and a lookahead through
// a quoted token finds no dead end.
void quoted_calls(infernix::text::GrammarCompiler& compiled) {
    // A call quoted inside a block quote's fence: every line after the quote's `> `.
    std::string in_quote = "> " + call("a");
    for (auto at = in_quote.find('\n'); at != std::string::npos; at = in_quote.find('\n', at + 1)) {
        in_quote.insert(at + 1, "> ");
    }
    const std::vector<std::string> quoted{"Format:\n```xml\n" + call("a") + "\n```\nDone.",
                                          "````markdown\n```xml\n" + call("a") + "\n```\n````\nDone.",
                                          "Use `" + call("a") + "` like this.",
                                          "Example:\n\n    " + call("a") + "\n\nDone.",
                                          "> Format:\n> ```xml\n" + in_quote + "\n> ```\nDone.",
                                          "```xml" + call("a") + "\n```\nDone.", "``` " + call("a") + "\n```"};
    // A span left open by a stray backtick on an earlier line does not reach the call at a line's start
    // (Strata #4923); a list item's continuation paragraph four columns in is the item's text, not code. The
    // model's token straight after a fence run opens a call, whether the run would open a fence or close one.
    const std::vector<std::string> real{"```\ncode\n```\n" + call("a"), "Example:\n    " + call("a"),
                                        "Use `x` then " + call("a"), "Let me use `run_commands to check.\n" + call("a"),
                                        "- Step one.\n\n    " + call("a"), "```" + call("a"),
                                        "```\ncode\n```" + call("a"),
                                        "```notes.md\n```tool_call\nx\n```\n\nMore.\n```" + call("a")};
    for (const bool strict : {false, true}) {
        const auto bound = contract(schema({{"type", "string"}}), strict);
        for (const std::string& text : quoted) {
            require(accepts(compiled, *bound, text), "the constraint opened a call at a token quoted in Markdown code");
            for (const std::size_t width : {std::size_t{1}, std::size_t{3}, std::size_t{7}, text.size()}) {
                frontend::ToolCallOutputDecoder decoder(bound, 64);
                std::string content;
                for (std::size_t at = 0; at < text.size(); at += width) { content += feed(decoder, text, at, width); }
                const auto terminal = decoder.finish();
                require(terminal.tool_calls.empty() && content + terminal.content == text,
                        "the decoder read a quoted call token as a call or lost bytes");
            }
        }
        for (const std::string& text : real) {
            require(accepts(compiled, *bound, text), "the constraint refused a call outside Markdown code");
            frontend::ToolCallOutputDecoder decoder(bound, 64);
            (void)feed(decoder, text);
            require(decoder.finish().tool_calls.size() == 1, "a call outside Markdown code did not open");
        }
        require(!accepts(compiled, *bound, "Use it: " + std::string(frontend::kToolCallOpen) + "` here."),
                "a call token outside Markdown code did not open a call");
        // The cost of that reading: a call token quoted in a three-backtick span at a line's start opens a call.
        require(!accepts(compiled, *bound, "```" + std::string(frontend::kToolCallOpen) + "``` opens a call."),
                "a call token straight after a fence run did not open a call");
        // Drafts through a quoted token: after it the answer's text goes on (inside a call the
        // backtick that follows would be refused).
        auto matcher      = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {});
        const auto drafts = tokens("Use `" + std::string(frontend::kToolCallOpen) + "` here.");
        const auto after  = static_cast<std::size_t>(std::find(drafts.begin(), drafts.end(), kToolCall) - drafts.begin()) + 1;
        const std::size_t stride = matcher->mask_words();
        std::vector<std::uint32_t> words(stride * (drafts.size() + 1));
        require(matcher->masks(drafts, words) == 0, "a lookahead through a quoted call token found a dead end");
        for (std::size_t p = after; p < drafts.size(); ++p) {
            const auto token = static_cast<std::size_t>(drafts[p]);
            require((words[p * stride + token / 32] >> (token % 32) & 1U) != 0,
                    "a lookahead refused the answer's text after a quoted call token");
        }
    }
}

// A call after a stray backtick on its line (GitHub #123) is free text to the grammar, which reads its token as quoted,
// and the grammar's call where one follows on the next line. The decoder makes both calls of the turn from every output
// the grammar admits, and never finds the two in disagreement.
void calls_in_open_spans(infernix::text::GrammarCompiler& compiled) {
    const auto bound        = contract(schema({{"type", "string"}}), false);
    const std::string stray = "Check line 435 (`\\`b_int`) first:";
    for (const auto& [text, calls] : std::vector<std::pair<std::string, std::size_t>>{
             {stray + call("a"), 1}, {stray + call("a") + "\n" + call("b"), 2}, {stray + call("a") + call("b"), 2},
             {stray + call("a") + "` is the format.\n" + call("b"), 1}}) {
        require(accepts(compiled, *bound, text), "the grammar refused an answer with a call in an open code span");
        for (const std::size_t width : {std::size_t{1}, std::size_t{3}, std::size_t{7}, text.size()}) {
            frontend::ToolCallOutputDecoder decoder(bound, 64);
            for (std::size_t at = 0; at < text.size(); at += width) { (void)feed(decoder, text, at, width); }
            require(decoder.finish().tool_calls.size() == calls, "a call in an open code span was not read as the turn's");
        }
    }
    // The grammar goes on holding the call it opened after the one in the span.
    require(!accepts(compiled, *bound, stray + call("a") + "\n" + call("b") + " Done."), "prose after the grammar's call was admitted");
    // A token in a value of the call in the span, at a line's start too, is that value's text to both: the grammar opens no
    // call there (a quoted one may name any tool), and the decoder runs the outer call with its document, never the quoted
    // ones. A strict tool's call, which no grammar held, stays text, the quoted ones with it.
    const std::string document = "Format:\n" + call("a", "other") + "\n" + call("b") + "\nDone.";
    for (const bool strict : {false, true}) {
        const auto tool = contract(schema({{"type", "string"}}), strict);
        for (const std::string& after : {std::string(), std::string(" Done."), "\n" + call("c")}) {
            const std::string text = stray + call(document) + after;
            require(accepts(compiled, *tool, text), "the grammar opened a call at a token in a value of a call in an open code span");
            std::vector<Json> wanted;
            if (!strict && after != " Done.") { wanted.push_back(Json{{"x", document}}); }
            if (after.starts_with('\n')) { wanted.push_back(Json{{"x", "c"}}); }
            for (const std::size_t width : {std::size_t{1}, std::size_t{7}, text.size()}) {
                frontend::ToolCallOutputDecoder decoder(tool, 64);
                for (std::size_t at = 0; at < text.size(); at += width) { (void)feed(decoder, text, at, width); }
                const auto terminal = decoder.finish();
                std::vector<Json> read;
                for (const auto& made : terminal.tool_calls) { read.push_back(Json::parse(made.arguments_json)); }
                require(read == wanted, "a call quoted in a value of a call in an open code span ran, or cut that value");
            }
        }
    }
}

// A raw value holds the whole call's closing lines when more value text follows (a file that documents
// the call format, Strata #4701, where the value was cut there): the grammar keeps the value open
// after them, the call still ends at its own closers before the end or the next call's token, and the
// decoder publishes the whole value, its streamed steps concatenating to the call. Text after closers
// with no later closer cannot end the output, and a bounded string keeps the plain exclusion.
void quoted_closers(infernix::text::GrammarCompiler& compiled) {
    const std::string closers  = "\n</parameter>\n</function>\n</tool_call>";
    const std::string document = "A call ends with:" + closers + "\nThen the reply goes on.";
    for (const bool strict : {false, true}) {
        const auto bound = contract(schema({{"type", "string"}}), strict);
        require(accepts(compiled, *bound, call(document)), "the grammar cut a value at quoted closing lines");
        require(accepts(compiled, *bound, "Writing.\n" + call(document) + "\n" + call("b")),
                "a value with quoted closing lines and a following call were refused");
        require(accepts(compiled, *bound, call("a")), "a plain call no longer ends at its closers");
        require(!accepts(compiled, *bound, call("a") + "\nThat wrote it."), "a call ended with prose after it");
        for (const std::size_t width : {std::size_t{1}, std::size_t{5}, std::size_t{4096}}) {
            const std::string text = "Writing.\n" + call(document);
            frontend::ToolCallOutputDecoder decoder(bound, 64);
            std::string streamed;
            const auto take = [&] {
                for (const infernix::ToolCallDelta& delta : decoder.take_call_deltas()) { streamed += delta.arguments; }
            };
            for (std::size_t at = 0; at < text.size(); at += width) {
                (void)feed(decoder, text, at, width);
                take();
            }
            const auto terminal = decoder.finish();
            take();
            require(terminal.tool_calls.size() == 1 &&
                        Json::parse(terminal.tool_calls[0].arguments_json) == Json{{"x", document}} &&
                        streamed == terminal.tool_calls[0].arguments_json,
                    "the decoder cut a value at quoted closing lines or streamed it differently");
        }
        // Drafts through the closers: the text after them is admitted, and so is the end after the
        // value's own closers.
        auto matcher = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {});
        for (const std::int32_t token : tokens("<tool_call>\n<function=call>\n<parameter=x>\na" + closers)) {
            matcher->accept(token);
        }
        matcher->confirm();
        const auto drafts        = tokens("\nb" + closers);
        const std::size_t stride = matcher->mask_words();
        std::vector<std::uint32_t> words(stride * (drafts.size() + 1));
        require(matcher->masks(drafts, words) == 0, "a lookahead through quoted closing lines found a dead end");
        for (std::size_t p = 0; p < drafts.size(); ++p) {
            const auto token = static_cast<std::size_t>(drafts[p]);
            require((words[p * stride + token / 32] >> (token % 32) & 1U) != 0,
                    "a lookahead refused the value text after quoted closing lines");
        }
        require((words[drafts.size() * stride + kEos / 32] >> (kEos % 32) & 1U) != 0,
                "a value's own closers after quoted ones did not admit the end");
    }
    const auto bounded = contract(schema({{"type", "string"}, {"maxLength", 100}}), true);
    require(!accepts(compiled, *bounded, call(document)), "a bounded string held quoted closing lines");
}

// Inside the reasoning a tool grammar refuses the `<tool_call>` token, which could never open a call
// there and would leave the model unable to end the turn (EOS is refused until the reasoning closes;
// ninferpro's incident: 65 and 145 calls written inside thinking). Its spelling in ordinary tokens stays
// reasoning text; after `</think>` and the separator the token opens calls as before. An assistant
// continuation holding the token inside the reasoning is not a prefix of the grammar.
void calls_in_thinking(infernix::text::GrammarCompiler& compiled) {
    const infernix::text::ReasoningFraming thinking{.close_token = kThinkEnd, .separator = "\n\n"};
    infernix::ToolChoice required;
    required.mode = infernix::ToolChoiceMode::Required;
    const auto allowed = [](const std::vector<std::uint32_t>& words, std::int32_t token) {
        return (words[static_cast<std::size_t>(token) / 32] >> (token % 32) & 1U) != 0;
    };
    for (const bool strict : {false, true}) {
        for (const auto& choice : {infernix::ToolChoice{}, required}) {
            const auto bound = contract(schema({{"type", "string"}}), strict, choice);
            auto matcher     = frontend::compile_tool_grammar(compiled, *bound, kToolCall, thinking, {});
            std::vector<std::uint32_t> words(matcher->mask_words());
            const auto step = [&](std::int32_t token) {
                require(matcher->masks({}, words) == 0 && allowed(words, token),
                        "the grammar refused a token of the reasoning or of the call after it");
                matcher->accept(token);
                matcher->confirm();
            };
            for (const std::int32_t token : tokens("Let me check the file. ")) { step(token); }
            require(matcher->masks({}, words) == 0 && !allowed(words, kToolCall) && !allowed(words, kEos) &&
                        allowed(words, kThinkEnd),
                    "the reasoning admitted the call token or the end, or refused its close");
            for (const std::int32_t token : tokens("```\n" + call("a"), true)) { step(token); }
            require(matcher->masks({}, words) == 0 && !allowed(words, kToolCall) && !allowed(words, kEos),
                    "a call spelled in ordinary tokens left the reasoning");
            step(kThinkEnd);
            for (const std::int32_t token : tokens("\n\n")) { step(token); }
            for (const std::int32_t token : tokens(call("a"))) { step(token); }
            require(matcher->masks({}, words) == 0 && allowed(words, kEos),
                    "a call after the reasoning did not complete the turn");
        }
    }
    const auto automatic = contract(schema({{"type", "string"}}), false);
    bool refused         = false;
    try {
        std::vector<std::int32_t> continuation = tokens("Plan: ");
        continuation.push_back(kToolCall);
        (void)frontend::compile_tool_grammar(compiled, *automatic, kToolCall, thinking, continuation);
    } catch (const infernix::RequestError&) { refused = true; }
    require(refused, "a continuation with the call token inside the reasoning was accepted");
}

// The grammar's raw string reads the `<tool_call>` token right after a call's closing lines (or after
// them and their `\n` when calls are not parallel) as value text, which the decoder refuses as a
// malformed call: the token is masked there for every choice, and a newline still opens the next call.
void calls_after_closers(infernix::text::GrammarCompiler& compiled) {
    infernix::ToolChoice required;
    required.mode = infernix::ToolChoiceMode::Required;
    infernix::ToolChoice single;
    single.parallel = false;
    for (const bool strict : {false, true}) {
        for (const auto& choice : {infernix::ToolChoice{}, required}) {
            const auto bound = contract(schema({{"type", "string"}}), strict, choice);
            require(!accepts(compiled, *bound, call("a") + call("b")),
                    "the call token right after a call's closing lines was admitted");
            require(accepts(compiled, *bound, call("a") + "\n" + call("b")),
                    "a call after a call's closing lines and a newline was refused");
        }
        const auto one = contract(schema({{"type", "string"}}), strict, single);
        require(accepts(compiled, *one, call("a")), "a single call was refused");
        require(!accepts(compiled, *one, call("a") + "\n" + call("b")),
                "a second call token was admitted where calls are not parallel");
    }
    // Its decoder still refuses that sequence, so the mask is what keeps the request alive.
    const auto bound = contract(schema({{"type", "string"}}), false);
    frontend::ToolCallOutputDecoder decoder(bound, 64);
    (void)feed(decoder, call("a") + call("b"));
    bool refused = false;
    try {
        (void)decoder.finish();
    } catch (const std::logic_error&) { refused = true; }
    require(refused, "the decoder accepted a call token right after a call's closing lines");
}

// A string value that never closes (Strata #5756, strata-nvfp4 #24) on the constrained route. A parameter
// name holds no line break, so an opener that lost its `>` cannot be generated (the grammar admits `>`
// there). A raw value ends only at `\n</parameter>`: after an inline nested pair, or after a closer that
// lost its `>`, the call's own closers are value text and the turn cannot end inside the value; a later
// closer ends it, and the decoder publishes the value the grammar read.
void unclosed_values(infernix::text::GrammarCompiler& compiled) {
    const auto allowed = [](const std::vector<std::uint32_t>& words, std::int32_t token) {
        return (words[static_cast<std::size_t>(token) / 32] >> (token % 32) & 1U) != 0;
    };
    const Json properties{{"path", {{"type", "string"}}}, {"new_string", {{"type", "string"}}}};
    const std::string path = "<tool_call>\n<function=call>\n<parameter=path>\ndocs/tools.md\n</parameter>\n";
    for (const bool strict : {false, true}) {
        Json source{{"type", "object"}, {"properties", properties}};
        if (strict) {
            source["required"]             = Json::array({"path", "new_string"});
            source["additionalProperties"] = false;
        }
        const auto bound = contract(source, strict);
        // The mask after `text`, every token of which the grammar admits.
        const auto mask_after = [&](const std::string& text) {
            auto matcher = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {});
            std::vector<std::uint32_t> words(matcher->mask_words());
            for (const std::int32_t token : tokens(text)) {
                require(matcher->masks({}, words) == 0 && allowed(words, token),
                        "the grammar refused a token of an unclosed value's prefix");
                matcher->accept(token);
                matcher->confirm();
            }
            require(matcher->masks({}, words) == 0, "the grammar found a dead end in an unclosed value");
            return words;
        };
        for (const std::string& opener : {std::string("<tool_call>\n<function=call>\n<parameter=path"),
                                          path + "<parameter=new_string"}) {
            const auto words = mask_after(opener);
            require(!allowed(words, '\n') && allowed(words, '>'), "a parameter name admitted a line break");
        }
        for (const std::string value : {std::string("<parameter=limit>25</parameter>"), std::string("hello\n</parameter")}) {
            const std::string open = path + "<parameter=new_string>\n" + value + "\n</function>\n</tool_call>";
            require(!allowed(mask_after(open), kEos), "the turn could end inside an unclosed value");
            const std::string closed = open + "\n</parameter>\n</function>\n</tool_call>";
            require(accepts(compiled, *bound, closed), "a later closer did not end an unclosed value");
            frontend::ToolCallOutputDecoder decoder(bound, 64);
            (void)feed(decoder, closed);
            const auto terminal = decoder.finish();
            require(terminal.tool_calls.size() == 1 &&
                        Json::parse(terminal.tool_calls[0].arguments_json) ==
                            Json{{"path", "docs/tools.md"}, {"new_string", value + "\n</function>\n</tool_call>"}},
                    "the decoder did not publish the value the grammar read");
        }
    }
}

// --tool-parameter-names declared (PromptOptions::declared_parameter_names, candidates ZA-01): a non-strict
// tool that declares parameters names only those, each once, in any order, and a raw value keeps a
// `\n</parameter>\n<parameter=NAME>` line whose NAME the call cannot take (undeclared, or already given) as
// its text, so an edit to a file that quotes a call keeps its content. The grammar admits each text, the
// decoder reads it the same way whole and a byte at a time, and the open mode reads the same text as more
// parameters.
void declared_parameter_lines(infernix::text::GrammarCompiler& compiled) {
    const auto allowed = [](const std::vector<std::uint32_t>& words, std::int32_t token) {
        return (words[static_cast<std::size_t>(token) / 32] >> (token % 32) & 1U) != 0;
    };
    const Json source{{"type", "object"},
                      {"properties", {{"path", {{"type", "string"}}}, {"new_string", {{"type", "string"}}}}}};
    const auto build = [&](bool declared) {
        const std::vector<std::string> definitions{
            Json{{"type", "function"}, {"function", {{"name", "call"}, {"parameters", source}}}}.dump()};
        return frontend::select_tool_call_contract(
            frontend::build_tool_call_output_contract(definitions, {}, false, declared), infernix::ToolChoice{});
    };
    const auto declared = build(true);
    const auto open     = build(false);
    require(declared->declared_names(declared->tools.front()) && !open->declared_names(open->tools.front()),
            "the contract did not carry the declared-names mode");
    const auto decode = [](const std::shared_ptr<const frontend::ToolCallOutputContract>& bound, const std::string& text,
                           bool bytewise) {
        frontend::ToolCallOutputDecoder decoder(bound, 64);
        if (bytewise) {
            for (std::size_t at = 0; at < text.size(); ++at) { (void)feed(decoder, text, at, 1); }
        } else {
            (void)feed(decoder, text);
        }
        const auto terminal = decoder.finish();
        require(terminal.tool_calls.size() == 1, "the decoder did not publish one call");
        return Json::parse(terminal.tool_calls[0].arguments_json);
    };
    const std::string head  = "<tool_call>\n<function=call>\n<parameter=path>\ndocs/tools.md\n</parameter>\n";
    const std::string close = "\n</parameter>\n</function>\n</tool_call>";
    struct Case {
        std::string text;
        Json declared_arguments;
        Json open_arguments;
    };
    const std::vector<Case> cases{
        // An undeclared name in a value: the value's text (open: another parameter).
        {head + "<parameter=new_string>\nsee\n</parameter>\n<parameter=limit>\n25" + close,
         {{"path", "docs/tools.md"}, {"new_string", "see\n</parameter>\n<parameter=limit>\n25"}},
         {{"path", "docs/tools.md"}, {"new_string", "see"}, {"limit", 25}}}, // undeclared: read as JSON
        // A declared name not given yet ends the value and opens that parameter, in both modes.
        {"<tool_call>\n<function=call>\n<parameter=path>\na.md\n</parameter>\n<parameter=new_string>\ny" + close,
         {{"path", "a.md"}, {"new_string", "y"}},
         {{"path", "a.md"}, {"new_string", "y"}}},
        // Any order: new_string before path.
        {"<tool_call>\n<function=call>\n<parameter=new_string>\ny\n</parameter>\n<parameter=path>\na.md" + close,
         {{"new_string", "y"}, {"path", "a.md"}},
         {{"new_string", "y"}, {"path", "a.md"}}},
    };
    for (const Case& item : cases) {
        require(accepts(compiled, *declared, item.text), "the declared-names grammar refused a call");
        require(decode(declared, item.text, false) == item.declared_arguments,
                "the declared-names decoder did not read the value the grammar keeps");
        require(decode(declared, item.text, true) == item.declared_arguments,
                "the declared-names decoder read a byte at a time differently");
        require(decode(open, item.text, false) == item.open_arguments, "the open decoder changed");
    }
    // A name already given, after a value: the value's text (open: the companion refuses the repeat).
    const std::string repeated = head + "<parameter=new_string>\na\n</parameter>\n<parameter=path>\nb" + close;
    require(accepts(compiled, *declared, repeated), "the declared-names grammar refused a repeated name as text");
    require(decode(declared, repeated, false) ==
                Json{{"path", "docs/tools.md"}, {"new_string", "a\n</parameter>\n<parameter=path>\nb"}},
            "a repeated name did not stay the value's text");
    require(!accepts(compiled, *open, repeated), "the open grammar admitted a repeated parameter name");
    // The first parameter must be declared: only `p` (path) and `n` (new_string) may follow its opener.
    auto matcher = frontend::compile_tool_grammar(compiled, *declared, kToolCall, {}, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    for (const std::int32_t token : tokens("<tool_call>\n<function=call>\n<parameter=")) {
        require(matcher->masks({}, words) == 0 && allowed(words, token), "the grammar refused a call opener");
        matcher->accept(token);
        matcher->confirm();
    }
    require(matcher->masks({}, words) == 0 && allowed(words, 'p') && allowed(words, 'n') && !allowed(words, 'l'),
            "the first parameter's name was not limited to the declared ones");
    require(accepts(compiled, *open, "<tool_call>\n<function=call>\n<parameter=limit>\n25" + close),
            "the open grammar refused an undeclared first parameter");
    // A call that names no parameter (both optional) stays admitted.
    const std::string empty = "<tool_call>\n<function=call>\n</function>\n</tool_call>";
    require(accepts(compiled, *open, empty) == accepts(compiled, *declared, empty),
            "the declared-names grammar changed whether a call may name no parameter");
}

// After a call's closing lines, a newline and the `<tool_call>` token, the next call is the only reading: a raw
// value may quote closing lines but not closing lines followed by `\n<tool_call>`. Before, the grammar also read
// that token as text of the previous value, so a second call it should have refused (an undeclared tool, a JSON
// call, a malformed parameter) was generated and the decoder failed the turn at its end ("committed tool grammar
// and parameter decoder disagree", Flash-Next 2026-11-11 and -13). Every text the grammar admits, the decoder
// reads to the same calls.
void second_call_framing(infernix::text::GrammarCompiler& compiled) {
    const std::string closers = "\n</parameter>\n</function>\n</tool_call>";
    for (const bool strict : {false, true}) {
        const auto bound = contract(schema({{"type", "string"}}), strict);
        for (const std::string& bad : {call("a") + "\n" + call("b", "nosuchtool"),
                                       call("a") + "\n<tool_call>{\"name\": \"call\"}" + closers,
                                       call("a") + "\n<tool_call>\n<function=call>\n<parameter=x\n>\nb" + closers,
                                       call("a") + "\n<tool_call>" + closers}) {
            require(!accepts(compiled, *bound, bad), "a malformed second call was admitted as text of the first value");
        }
        require(!accepts(compiled, *bound, call("a" + closers + "\n<tool_call>\nb")),
                "a value quoted closing lines and the next call's opener");
        // What stays: two calls, a value quoting closing lines (with or without more text after them), and the
        // spelling of the token inside a value.
        for (const std::string& good :
             {call("a") + "\n" + call("b"), call("a" + closers), call("a" + closers + "\nb"),
              call("a" + closers + "\n") + "\n" + call("b"), call("see <tool_call> here")}) {
            require(accepts(compiled, *bound, good), "a well-formed text was refused");
            frontend::ToolCallOutputDecoder decoder(bound, 64);
            (void)feed(decoder, good);
            bool read = true;
            try {
                (void)decoder.finish();
            } catch (const std::logic_error&) { read = false; }
            require(read, "the decoder refused a text the grammar admits");
        }
        // The mask after closers, a newline and the token: only the declared function's opener goes on.
        auto matcher = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {});
        for (const std::int32_t token : tokens(call("a") + "\n<tool_call>\n<function=")) {
            matcher->accept(token);
            matcher->confirm();
        }
        std::vector<std::uint32_t> words(matcher->mask_words());
        require(matcher->masks({}, words) == 0, "the second call's name found a dead end");
        const auto allowed = [&](char byte) {
            const auto t = static_cast<std::uint32_t>(static_cast<unsigned char>(byte));
            return (words[t / 32] >> (t % 32) & 1U) != 0;
        };
        require(allowed('c') && !allowed('n') && !allowed('{'), "the second call's name was not held to the declared tools");
    }
}

// The session's grammar reads no call: inside one its masks are the companion's (every byte token a free-text value
// may take, no token without bytes but the turn's end where the calls may end). A strict tool's constrained values
// are the values grammar's, whose object requires nothing: a call may give any parameter first, and the companion
// keeps the required ones.
void values_grammar() {
    constexpr std::int32_t kSpecial = 259; // a special token (no bytes)
    std::vector<std::string> vocabulary;
    for (int i = 0; i < 256; ++i) vocabulary.emplace_back(1, static_cast<char>(i));
    vocabulary.emplace_back();
    vocabulary.emplace_back(frontend::kToolCallOpen);
    vocabulary.emplace_back("</think>");
    vocabulary.emplace_back();
    infernix::text::GrammarCompiler compiled(std::move(vocabulary), {kEos}, 32 * 1024 * 1024);

    const auto open = contract(schema({{"type", "string"}}), false);
    const auto mask = [&](const frontend::ToolCallOutputContract& bound, std::string_view text) {
        auto matcher = frontend::compile_tool_grammar(compiled, bound, kToolCall, {}, {});
        std::vector<std::uint32_t> words(matcher->mask_words());
        for (const std::int32_t token : tokens(text)) {
            matcher->accept(token);
            matcher->confirm();
        }
        require(matcher->masks({}, words) == 0, "a walk of the values pins found a dead end");
        return words;
    };
    const auto allowed = [](const std::vector<std::uint32_t>& words, std::int32_t token) {
        return (words[static_cast<std::size_t>(token) / 32] >> (token % 32) & 1U) != 0;
    };
    const std::string value = "<tool_call>\n<function=call>\n<parameter=x>\nsome ";
    const auto in_value     = mask(*open, value);
    for (int byte = 0x20; byte < 0x7F; ++byte) {
        require(allowed(in_value, byte), "a free-text value refused a printable byte token");
    }
    require(!allowed(in_value, kSpecial) && !allowed(in_value, kEos), "a call took a token without bytes");
    const auto after_call = mask(*open, call("text") + "\n");
    require(!allowed(after_call, kSpecial) && !allowed(after_call, kEos) && allowed(after_call, kToolCall),
            "after a call's line break the turn could end, a token without bytes was taken or the next call refused");
    require(allowed(mask(*open, call("text")), kEos), "the turn could not end after a complete call");

    const Json optional{{"type", "object"},
                        {"properties",
                         {{"a", {{"type", "string"}, {"pattern", "^[a-z]+$"}}},
                          {"b", {{"type", "integer"}, {"minimum", 5}}},
                          {"c", {{"type", "integer"}}}}},
                        {"required", {"c"}},
                        {"additionalProperties", false}};
    const auto strict = contract(optional, true);
    const auto parameters = [](std::initializer_list<std::pair<const char*, const char*>> values) {
        std::string text = "<tool_call>\n<function=call>\n";
        for (const auto& [name, value] : values) {
            text += "<parameter=" + std::string(name) + ">\n" + value + "\n</parameter>\n";
        }
        return text + "</function>\n</tool_call>";
    };
    require(accepts(compiled, *strict, parameters({{"c", "1"}})), "a strict call could not give a later parameter first");
    require(accepts(compiled, *strict, parameters({{"b", "7"}, {"c", "1"}})), "a strict call could not skip a parameter");
    require(accepts(compiled, *strict, parameters({{"a", "word"}, {"c", "1"}})), "a patterned value was refused");
    require(!accepts(compiled, *strict, parameters({{"b", "3"}, {"c", "1"}})), "a value below its minimum was taken");
    require(!accepts(compiled, *strict, parameters({{"a", "Word"}, {"c", "1"}})), "a value outside its pattern was taken");
    require(!accepts(compiled, *strict, parameters({{"c", "\"1\""}})), "a string was taken for an integer");
    require(!accepts(compiled, *strict, parameters({{"b", "7"}})), "a strict call closed without a required parameter");

    // IC-D15: optional parameters that admit no value are never named (after their name no token was legal and the
    // request failed), and the calls without them stay whole. Each reachable state of the walk has a legal token.
    const Json dead{{"type", "object"},
                    {"properties",
                     {{"a", {{"type", "integer"}}},
                      {"never", false},
                      {"empty", {{"type", "string"}, {"minLength", 2}, {"maxLength", 1}}},
                      {"c", {{"type", "integer"}}}}},
                    {"required", {"c"}},
                    {"additionalProperties", false}};
    const auto without = contract(dead, true);
    require(accepts(compiled, *without, parameters({{"a", "1"}, {"c", "2"}})) && accepts(compiled, *without, parameters({{"c", "2"}})),
            "a strict call beside parameters without a value was refused");
    const std::string named = "<tool_call>\n<function=call>\n<parameter=";
    const auto names        = mask(*without, named);
    require(allowed(names, 'a') && allowed(names, 'c') && !allowed(names, 'n') && !allowed(names, 'e'),
            "a strict call could name a parameter that admits no value");

    // The observation's cache access covers the values grammar: a request whose session grammar another request
    // compiles (or compiled) but whose values grammar is new built a grammar.
    auto fresh          = compiler();
    const auto deferred = infernix::text::GrammarCompiler::Compile::Deferred;
    const auto first    = contract(schema({{"type", "integer"}}), true);
    const auto second   = contract(schema({{"type", "integer"}, {"minimum", 1}}), true);
    const auto session  = [&](const frontend::ToolCallOutputContract& bound) {
        return frontend::compile_tool_grammar(fresh, bound, kToolCall, {}, {}, {}, deferred);
    };
    // Each stays open: a compile that no request waits for any more is cancelled, and the next request builds again.
    const auto one = session(*first), two = session(*second);
    require(one->observation().cache == infernix::ConstraintCacheAccess::Built, "a request's new grammars were not built");
    require(two->observation().cache == infernix::ConstraintCacheAccess::Built,
            "a new values grammar beside a known session grammar was reported as a cache hit");
    require(session(*second)->observation().cache != infernix::ConstraintCacheAccess::Built, "a known values grammar was reported as built");
}

// A JSON answer beside the calls is the request's schema whether or not its grammar compiles (with required calls it
// does not): an invalid one is refused with its own error every time, as alone; a valid one is taken every time.
void answer_schemas() {
    auto compiled = compiler();
    const auto invalid =
        infernix::OutputConstraint::json_schema(R"({"type":"object","properties":{"a":{"type":"strin"}}})");
    const auto valid = infernix::OutputConstraint::json_schema(R"({"type":"object","properties":{"a":{"type":"string"}}})");
    std::optional<infernix::RequestError> alone;
    try {
        (void)compiled.compile(invalid, {}, {});
    } catch (const infernix::RequestError& error) { alone = error; }
    require(alone.has_value(), "the invalid answer schema was accepted alone");
    infernix::ToolChoice required;
    required.mode = infernix::ToolChoiceMode::Required;
    for (const auto& bound : {contract(schema({{"type", "string"}}), false),
                              contract(schema({{"type", "string"}}), false, required)}) {
        for (int round = 0; round < 2; ++round) {
            std::optional<infernix::RequestError> beside;
            try {
                (void)frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {}, invalid);
            } catch (const infernix::RequestError& error) { beside = error; }
            require(beside && beside->kind() == alone->kind() && beside->pointer() == alone->pointer(),
                    "an invalid answer schema beside tools lost its request error");
            require(frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {}, valid) != nullptr,
                    "a valid answer schema beside tools was refused");
        }
    }
}

// A parameter a declared non-strict tool does not declare counts as a schema mismatch on the constrained
// (streamed) route, as the whole-text route counts it (candidates QA-14).
void undeclared_parameters() {
    const auto open        = contract(schema({{"type", "string"}}), false);
    const std::string text = "<tool_call>\n<function=call>\n<parameter=extra>\n1\n</parameter>\n</function>\n</tool_call>";
    frontend::ToolCallOutputDecoder decoder(open, 64);
    (void)feed(decoder, text);
    const auto terminal = decoder.finish();
    require(terminal.tool_calls.size() == 1 && terminal.diagnostics.schema_mismatch_arguments == 1,
            "a streamed call's undeclared parameter was not counted as a schema mismatch");
}

// A strict tool whose root is a reference: its required properties are the referenced object's, as the grammar
// enforces them, so required_arguments_missing counts them.
void referenced_required() {
    const Json root = {{"$ref", "#/$defs/p"},
                       {"$defs",
                        {{"p",
                          {{"type", "object"},
                           {"properties", {{"value", {{"type", "string"}}}}},
                           {"required", Json::array({"value"})},
                           {"additionalProperties", false}}}}}};
    const auto bound = contract(root, true);
    require(bound && bound->tools.size() == 1 && bound->tools[0].required == std::vector<std::string>{"value"},
            "a strict tool's referenced root lost its required properties");
}

// PromptOptions::withdrawn_tool_names (Anthropic mid-conversation tool changes): a withdrawn listed declaration
// leaves the contract, a deferred declaration may then take its name (a redefinition), and a contract every
// declaration of which is withdrawn is none at all.
void withdrawn_declarations() {
    const auto declaration = [](const char* name, Json parameters) {
        return Json{{"type", "function"}, {"function", {{"name", name}, {"parameters", std::move(parameters)}}}}.dump();
    };
    const std::vector<std::string> listed{declaration("weather", schema({{"type", "string"}})),
                                          declaration("docs", schema({{"type", "string"}}))};
    const std::vector<std::string> redefinition{declaration("weather", schema({{"type", "integer"}}))};
    const std::vector<std::string> withdrawn{"weather"};
    const auto contract = frontend::build_tool_call_output_contract(listed, redefinition, false, false, withdrawn);
    require(contract && contract->tools.size() == 2 && contract->tools[0].name == "docs" &&
                contract->tools[1].name == "weather" && contract->tools[1].declaration_index == 2 &&
                contract->tools[1].schema_json.find("integer") != std::string::npos,
            "a withdrawn listed declaration stayed in the contract or its redefinition was lost");
    bool duplicate = false;
    try {
        (void)frontend::build_tool_call_output_contract(listed, redefinition);
    } catch (const std::exception&) { duplicate = true; }
    require(duplicate, "a deferred declaration took a listed name that was not withdrawn");
    const std::vector<std::string> both{"weather", "docs"};
    require(!frontend::build_tool_call_output_contract(listed, {}, false, false, both),
            "a contract whose declarations were all withdrawn was not empty");
}

// Calls quoted inside a free-text value (a file or an edit that documents the call format, each `<tool_call>` the
// model's token). A quoted call is its value's text up to its closing lines, so its other parameter lines and a second
// quoted call right after it stay text, and an output cut right after its closing lines leaves the call cut. A snippet
// that never opens a quoted parameter, or a quoted call without parameters, leaves the value's own lines as they
// were, and inside a quoted parameter a line naming a parameter the outer call may still give opens it (the
// tolerant free route's reading). Every prefix reads alike in the grammar and the decoder, ended by the model or cut,
// and continues to the same calls as a client's prefix, which is refused where the model could end its turn (a
// quoted call's closing lines last, as any closing lines).
enum class Names { Open, Declared, Strict };

std::shared_ptr<const frontend::ToolCallOutputContract> quoting_tools(Names names, bool parallel = true) {
    const auto tool = [&](const char* name, const Json& properties) {
        Json parameters{{"type", "object"}, {"properties", properties}};
        if (names == Names::Strict) {
            Json required = Json::array();
            for (auto item = properties.begin(); item != properties.end(); ++item) required.push_back(item.key());
            parameters["required"]             = required;
            parameters["additionalProperties"] = false;
        }
        return Json{{"type", "function"},
                    {"function", {{"name", name}, {"parameters", parameters}, {"strict", names == Names::Strict}}}}
            .dump();
    };
    const Json text{{"type", "string"}};
    const std::vector<std::string> definitions{
        tool("edit", {{"old_string", text}, {"new_string", text}}),
        tool("write_file", {{"path", text}, {"content", text}}),
        tool("get_weather", {{"city", text}}),
        tool("search", {{"query", text}, {"limit", {{"type", "integer"}}}})};
    infernix::ToolChoice choice;
    choice.parallel = parallel;
    return frontend::select_tool_call_contract(
        frontend::build_tool_call_output_contract(definitions, {}, false, names == Names::Declared), choice);
}

std::string tool_call(std::string_view name, const std::vector<std::pair<std::string, std::string>>& parameters) {
    std::string text = "<tool_call>\n<function=" + std::string(name) + ">\n";
    for (const auto& [key, value] : parameters) text += "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
    return text + "</function>\n</tool_call>";
}

struct DecodedCalls {
    std::vector<std::pair<std::string, Json>> calls;
    bool streamed_whole = true; // each complete call's streamed steps concatenate to its arguments
};

DecodedCalls decode_calls(const std::shared_ptr<const frontend::ToolCallOutputContract>& bound, const std::string& text,
                          std::size_t width, infernix::FinishReason reason = infernix::FinishReason::StopToken) {
    frontend::ToolCallOutputDecoder decoder(bound, 64);
    std::vector<std::string> streamed;
    const auto take = [&] {
        for (const infernix::ToolCallDelta& delta : decoder.take_call_deltas()) {
            if (streamed.size() <= delta.index) streamed.resize(delta.index + 1);
            streamed[delta.index] += delta.arguments;
        }
    };
    for (std::size_t at = 0; at < text.size(); at += width) {
        (void)feed(decoder, text, at, width);
        take();
    }
    const auto terminal = decoder.finish(reason);
    take();
    DecodedCalls result;
    for (std::size_t index = 0; index < terminal.tool_calls.size(); ++index) {
        const auto& call = terminal.tool_calls[index];
        result.calls.emplace_back(call.name, Json::parse(call.arguments_json));
        result.streamed_whole = result.streamed_whole && index < streamed.size() && streamed[index] == call.arguments_json;
    }
    return result;
}

// Every prefix of `text`: the grammar admits its next token, and the decoder reads it, cut there or (where the grammar
// admits the end) ended by the model, without disagreeing with the grammar.
void prefixes_agree(infernix::text::GrammarCompiler& compiled,
                    const std::shared_ptr<const frontend::ToolCallOutputContract>& bound, const std::string& text,
                    const char* message) {
    auto matcher = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    const auto allowed = [&](std::int32_t token) {
        return (words[static_cast<std::size_t>(token) / 32] >> (token % 32) & 1U) != 0;
    };
    const auto ids = tokens(text);
    std::string prefix;
    for (std::size_t at = 0;; ++at) {
        require(matcher->masks({}, words) == 0, message);
        for (const auto reason : {infernix::FinishReason::OutputLimit, infernix::FinishReason::StopToken}) {
            if (reason == infernix::FinishReason::StopToken && !allowed(kEos)) continue;
            frontend::ToolCallOutputDecoder decoder(bound, 64);
            (void)feed(decoder, prefix);
            try {
                (void)decoder.finish(reason);
            } catch (const std::logic_error&) { require(false, message); }
        }
        if (at == ids.size()) break;
        require(allowed(ids[at]), message);
        matcher->accept(ids[at]);
        matcher->confirm();
        prefix += ids[at] == kToolCall ? std::string(frontend::kToolCallOpen) : std::string(1, static_cast<char>(ids[at]));
    }
}

// `text` as a client's prefix (a continuation) cut after each of its tokens: the decoder refuses the prefix exactly
// where it holds a complete call (an output cut there keeps one) or the grammar lets the model end its turn (closing
// lines last), and otherwise the grammar and the decoder continue from it to `calls`. Returns the first disagreement,
// or nothing.
std::string continuation_failure(infernix::text::GrammarCompiler& compiled,
                                 const std::shared_ptr<const frontend::ToolCallOutputContract>& bound,
                                 const std::string& text, const std::vector<std::pair<std::string, Json>>& calls) {
    const auto ids    = tokens(text);
    std::size_t split = 0;
    for (std::size_t count = 1; count < ids.size(); ++count) {
        split += ids[count - 1] == kToolCall ? frontend::kToolCallOpen.size() : 1;
        const std::string prefix = text.substr(0, split);
        const std::string where  = " after " + std::to_string(split) + " bytes";
        auto matcher             = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, tokens(prefix));
        std::vector<std::uint32_t> words(matcher->mask_words());
        if (matcher->masks({}, words) != 0) return "the grammar found a dead end" + where;
        const bool ends = (words[kEos / 32] >> (kEos % 32) & 1U) != 0 ||
                          !decode_calls(bound, prefix, prefix.size(), infernix::FinishReason::OutputLimit).calls.empty();
        frontend::ToolCallOutputDecoder decoder(bound, 64);
        bool refused = false;
        try {
            decoder.initialize_continuation(prefix);
        } catch (const infernix::RequestError& error) {
            if (error.kind() != infernix::RequestErrorKind::InvalidToolConstraint) throw;
            refused = true;
        }
        if (refused != ends) {
            return std::string(refused ? "refused a continuation the model could not end" : "continued past an end") + where;
        }
        if (refused) continue;
        for (std::size_t at = count; at < ids.size(); ++at) {
            if (matcher->masks({}, words) != 0 || (words[static_cast<std::size_t>(ids[at]) / 32] >> (ids[at] % 32) & 1U) == 0) {
                return "the continued grammar refused byte " + std::to_string(at) + where;
            }
            matcher->accept(ids[at]);
            matcher->confirm();
        }
        (void)feed(decoder, text, split);
        const auto terminal = decoder.finish();
        std::vector<std::pair<std::string, Json>> decoded;
        for (const auto& call : terminal.tool_calls) decoded.emplace_back(call.name, Json::parse(call.arguments_json));
        if (decoded != calls) return "the continued decoder read " + std::to_string(decoded.size()) + " calls" + where;
    }
    return {};
}

void quoted_calls_in_values(infernix::text::GrammarCompiler& compiled) {
    const auto weather = [](const char* city) { return tool_call("get_weather", {{"city", city}}); };
    const std::string search = tool_call("search", {{"query", "x"}, {"limit", "3"}});
    const std::string opener = "<tool_call>\n<function=get_weather>";
    const std::string in_parameter = opener + "\n<parameter=city>\nParis";
    const std::string two = "Two calls in one turn:\n" + weather("Paris") + "\n" + weather("Rome") + "\nEach is a call.";
    struct Case {
        const char* what;
        std::string text;
        std::vector<std::pair<std::string, Json>> calls;
    };
    const std::vector<Case> cases{
        // What the quoted calls change.
        {"two quoted calls back to back stay the value's text",
         tool_call("write_file", {{"path", "d.md"}, {"content", two}}),
         {{"write_file", {{"path", "d.md"}, {"content", two}}}}},
        {"a quoted call's second parameter stays the value's text",
         tool_call("write_file", {{"path", "d.md"}, {"content", "Search:\n" + search + "\nDone."}}),
         {{"write_file", {{"path", "d.md"}, {"content", "Search:\n" + search + "\nDone."}}}}},
        {"a snippet past a quoted parameter's closer keeps the next quoted line as text",
         tool_call("edit", {{"old_string", in_parameter + "\n</parameter>\n<parameter=limit>\n3"}, {"new_string", "X"}}),
         {{"edit", {{"old_string", in_parameter + "\n</parameter>\n<parameter=limit>\n3"}, {"new_string", "X"}}}}},
        // What stays as it was.
        {"an opener-only snippet, then the call's next parameter",
         tool_call("edit", {{"old_string", opener}, {"new_string", "X"}}),
         {{"edit", {{"old_string", opener}, {"new_string", "X"}}}}},
        {"a snippet ending inside a quoted parameter, then the call's next parameter",
         tool_call("edit", {{"old_string", in_parameter}, {"new_string", "Lyon"}}),
         {{"edit", {{"old_string", in_parameter}, {"new_string", "Lyon"}}}}},
        {"a quoted call without parameters, then the call's next parameter",
         tool_call("edit", {{"old_string", "<tool_call>\n<function=ping>\n</function>\n</tool_call>"}, {"new_string", "X"}}),
         {{"edit", {{"old_string", "<tool_call>\n<function=ping>\n</function>\n</tool_call>"}, {"new_string", "X"}}}}},
        {"a quoted call, text, and a real call after the value's own closers",
         tool_call("write_file", {{"path", "a.md"}, {"content", "See:\n" + weather("Rome") + "\nend"}}) + "\n" +
             weather("Paris"),
         {{"write_file", {{"path", "a.md"}, {"content", "See:\n" + weather("Rome") + "\nend"}}},
          {"get_weather", {{"city", "Paris"}}}}},
        {"an opener-only snippet, then a real call",
         tool_call("edit", {{"old_string", opener}, {"new_string", "X"}}) + "\n" + weather("Paris"),
         {{"edit", {{"old_string", opener}, {"new_string", "X"}}}, {"get_weather", {{"city", "Paris"}}}}},
        {"the model ends its turn right after a quoted call's closing lines",
         "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nSee:\n" +
             weather("Rome"),
         {{"write_file", {{"path", "a.md"}, {"content", "See:\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome"}}}}},
        {"a whole quoted call in the call's first parameter, then its next parameter",
         tool_call("edit", {{"old_string", weather("Paris")}, {"new_string", "X"}}),
         {{"edit", {{"old_string", weather("Paris")}, {"new_string", "X"}}}}},
        {"a value that ends on a quoted call's closing lines",
         tool_call("write_file", {{"path", "a.md"}, {"content", "See:\n" + weather("Rome")}}),
         {{"write_file", {{"path", "a.md"}, {"content", "See:\n" + weather("Rome")}}}}},
        {"closing lines without a quoted call in the call's first parameter, then its next parameter",
         tool_call("edit", {{"old_string", "Ends with:\n</parameter>\n</function>\n</tool_call>\nmore"}, {"new_string", "X"}}),
         {{"edit", {{"old_string", "Ends with:\n</parameter>\n</function>\n</tool_call>\nmore"}, {"new_string", "X"}}}}},
    };
    // Every failure is listed (names, parallel, case, what failed) before the test fails.
    std::vector<std::string> failures;
    for (const Names names : {Names::Open, Names::Declared, Names::Strict}) {
        for (const bool parallel : {true, false}) {
            const auto bound      = quoting_tools(names, parallel);
            const std::string tag = std::string(names == Names::Open ? "open" : names == Names::Declared ? "declared" : "strict") +
                                    (parallel ? " parallel: " : " single: ");
            for (const Case& item : cases) {
                if (!parallel && item.calls.size() > 1) continue;
                if (!accepts(compiled, *bound, item.text)) failures.push_back(tag + item.what + " (grammar refused it)");
                for (const std::size_t width : {std::size_t{1}, std::size_t{7}, item.text.size()}) {
                    try {
                        const DecodedCalls decoded = decode_calls(bound, item.text, width);
                        if (decoded.calls != item.calls || !decoded.streamed_whole) {
                            failures.push_back(tag + item.what + " (decoded " + std::to_string(decoded.calls.size()) +
                                               " calls" + (decoded.calls.empty() ? "" : ", first " + decoded.calls[0].second.dump()) +
                                               ")");
                            break;
                        }
                    } catch (const std::exception& error) {
                        failures.push_back(tag + item.what + " (decoder: " + error.what() + ")");
                        break;
                    }
                }
                try {
                    prefixes_agree(compiled, bound, item.text, "a prefix disagreed or found a dead end");
                    const std::string continued = continuation_failure(compiled, bound, item.text, item.calls);
                    if (!continued.empty()) failures.push_back(tag + item.what + " (continuation: " + continued + ")");
                } catch (const std::exception& error) { failures.push_back(tag + item.what + " (" + error.what() + ")"); }
            }
            // An output cut right after a quoted call's closing lines leaves the call cut, not complete.
            const std::string cut =
                "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\nSee:\n" +
                weather("Rome");
            if (!decode_calls(bound, cut, cut.size(), infernix::FinishReason::OutputLimit).calls.empty()) {
                failures.push_back(tag + "an output cut right after a quoted call's closing lines published the call");
            }
        }
    }
    for (const std::string& failure : failures) std::cerr << "quoted calls in values: " << failure << '\n';
    require(failures.empty(), "calls quoted in values were misread (listed above)");
}

void run() {
    auto compiled = compiler();
    withdrawn_declarations();
    undeclared_parameters();
    referenced_required();
    answer_schemas();
    basic_contracts(compiled);
    selected_contracts(compiled);
    quoted_calls(compiled);
    calls_in_open_spans(compiled);
    quoted_closers(compiled);
    calls_in_thinking(compiled);
    calls_after_closers(compiled);
    unclosed_values(compiled);
    declared_parameter_lines(compiled);
    second_call_framing(compiled);
    quoted_calls_in_values(compiled);
    values_grammar();
    infernix::ToolChoice required;
    required.mode = infernix::ToolChoiceMode::Required;
    auto fixed =
        contract(schema({{"type", "integer"}, {"minimum", 2}, {"maximum", 3}}), true, required);
    require(accepts(compiled, *fixed, call("2")), "strict integer rejected");
    require(!accepts(compiled, *fixed, call("4")), "integer range ignored");
    require(!accepts(compiled, *fixed, call("\"2\"")), "integer coerced from string");
    require(!accepts(compiled, *fixed, "ordinary answer"), "required choice admitted text");
    require(accepts(compiled, *fixed, call("2") + "\n" + call("3")), "parallel calls rejected");
    {
        const auto tool = [](const char* name, int minimum) {
            const auto parameters = schema({{"type", "integer"}, {"minimum", minimum}});
            return Json{{"type", "function"},
                        {"function", {{"name", name}, {"parameters", parameters}, {"strict", true}}}}.dump();
        };
        const std::vector<std::string> definitions{tool("add", 2), tool("save", 2), tool("send", 3)};
        const auto bound = frontend::select_tool_call_contract(
            frontend::build_tool_call_output_contract(definitions), required);
        require(accepts(compiled, *bound, call("2", "add") + "\n" + call("2", "save")),
                "parallel calls to different tools with the same schema rejected");
        require(!accepts(compiled, *bound, call("1", "save")), "second tool lost its minimum");
        require(!accepts(compiled, *bound, call("2", "send")), "different minimum ignored");
    }
    {
        const auto tool = [](const char* name, const char* field, Json value) {
            const Json parameters{{"type", "object"},
                                  {"properties", {{field, value}, {"count", {{"type", "integer"}}}}},
                                  {"required", {field, "count"}}, {"additionalProperties", false}};
            return Json{{"type", "function"},
                        {"function", {{"name", name}, {"parameters", parameters}, {"strict", true}}}}.dump();
        };
        const std::vector<std::string> definitions{
            tool("find", "query", {{"type", "string"}}), tool("write", "content", {{"type", "string"}}),
            tool("code", "content", {{"type", "string"}, {"pattern", "^A+$"}})};
        const auto bound = frontend::select_tool_call_contract(
            frontend::build_tool_call_output_contract(definitions), required);
        const auto find = tool_call("find", {{"query", "one\n</param"}, {"count", "1"}});
        const auto write = tool_call("write", {{"content", "two\n</paramX>"}, {"count", "2"}});
        require(accepts(compiled, *bound, find + "\n" + write), "a partial closing tag ended a free parameter");
        require(!accepts(compiled, *bound, tool_call("write", {{"query", "t"}, {"count", "2"}})),
                "tool accepted another tool's key");
        require(accepts(compiled, *bound, tool_call("code", {{"content", "AA"}, {"count", "1"}})) &&
                !accepts(compiled, *bound, tool_call("code", {{"content", "AB"}, {"count", "1"}})),
                "a constrained string became free");
    }
    required.parallel = false;
    auto single       = contract(schema({{"type", "integer"}}), true, required);
    require(!accepts(compiled, *single, call("2") + "\n" + call("3")),
            "single choice admitted second call");
    auto automatic = contract(schema({{"type", "string"}}), true);
    require(accepts(compiled, *automatic, "ordinary answer"), "auto rejected plain text");
    require(accepts(compiled, *automatic, "Calling.\n\n" + call("你好")),
            "auto rejected preface/call");
    require(!accepts(compiled, *automatic,
                     "<tool_call>\n<function=unknown>\n</function>\n</tool_call>"),
            "auto escaped through free text");
    // Only the `<tool_call>` token opens a call; its spelling in ordinary tokens is free text that
    // the grammar admits and the decoder publishes as content.
    require(accepts_tokens(compiled, *automatic,
                           tokens("<tool_call>\n<function=unknown>\n</function>\n</tool_call>", true)),
            "auto read a spelled marker as a call opener");
    require(!accepts_tokens(compiled, *fixed, tokens(call("2"), true)),
            "a required call accepted a spelled opener");
    {
        const std::string text = "Calling.\n" + call("2");
        frontend::ToolCallOutputDecoder spelled(automatic, 64);
        std::string visible = spelled.feed({text, {}});
        const auto terminal = spelled.finish();
        require(visible + terminal.content == text && terminal.tool_calls.empty() &&
                    !terminal.diagnostics.marker_seen,
                "a spelled marker opened a constrained call");
    }
    auto disabled = required;
    disabled.mode = infernix::ToolChoiceMode::None;
    auto no_tools = contract(schema({{"type", "string"}}), true, disabled);
    require(accepts(compiled, *no_tools, "ordinary answer") &&
                !accepts(compiled, *no_tools, call("a")),
            "none allowed a tool marker");
    require(accepts_tokens(compiled, *no_tools, tokens(call("a"), true)),
            "none refused the marker spelled as text");
    infernix::ToolChoice basic;
    basic.constraints = infernix::ToolConstraintMode::Basic;
    auto structure    = contract(schema({{"type", "integer"}, {"minimum", 2}}), false, basic);
    require(accepts(compiled, *structure, call("not an integer")),
            "basic unexpectedly enforced argument types");
    auto bounded =
        contract(schema({{"type", "string"}, {"minLength", 1}, {"maxLength", 2}}), true, required);
    require(accepts(compiled, *bounded, call("😀")), "Unicode length mismatch");
    require(!accepts(compiled, *bounded, call("abc")), "length bound dropped");
    auto patterned = contract(schema({{"type", "string"}, {"pattern", "p"}}), true, required);
    require(accepts(compiled, *patterned, call("apple")), "raw pattern lost search semantics");
    require(!accepts(compiled, *patterned, call("none")), "raw pattern ignored");
    auto intersection = contract(
        schema({{"type", "string"}, {"pattern", "你|😀"}, {"minLength", 2}, {"maxLength", 3}}),
        true, required);
    require(accepts(compiled, *intersection, call("你好")) &&
                accepts(compiled, *intersection, call("😀ab")) &&
                !accepts(compiled, *intersection, call("你")) &&
                !accepts(compiled, *intersection, call("你abc")) &&
                !accepts(compiled, *intersection, call("abc")),
            "strict string conjunction lost pattern or Unicode length");
    auto conjunction = contract(schema({{"allOf",
                                         {Json{{"type", "string"}, {"pattern", "a"}},
                                          Json{{"pattern", "b"}, {"maxLength", 3}}}}}),
                                true, required);
    require(accepts(compiled, *conjunction, call("ab")) &&
                !accepts(compiled, *conjunction, call("aaaa")),
            "strict parameter domain disagrees with normalized conjunction");
    const auto value = std::string("  你好\n");
    frontend::ToolCallOutputDecoder decoder(automatic, 64);
    const auto text = call(value);
    for (std::size_t at = 0; at < text.size(); ++at)
        require(feed(decoder, text, at, 1).empty(), "tool bytes leaked");
    auto result = decoder.finish();
    require(result.tool_calls.size() == 1 &&
                Json::parse(result.tool_calls[0].arguments_json)["x"] == value,
            "raw string changed");
    auto nested           = contract(schema({{"type", "object"},
                                             {"properties", {{"s", {{"type", "string"}}}}},
                                             {"required", {"s"}},
                                             {"additionalProperties", false}}),
                                     true, required);
    const auto json_value = std::string(R"({"s": "</parameter>"})");
    require(accepts(compiled, *nested, call(json_value)), "nested marker rejected");
    frontend::ToolCallOutputDecoder json_decoder(nested, 64);
    (void)feed(json_decoder, call(json_value));
    require(Json::parse(json_decoder.finish().tool_calls[0].arguments_json)["x"]["s"] ==
                "</parameter>",
            "nested marker broke parser");
    const auto two = call("2") + "\n" + call("3");
    for (auto reason : {infernix::FinishReason::OutputLimit, infernix::FinishReason::Cancelled})
        for (std::size_t cut = 0; cut < two.size(); ++cut) {
            frontend::ToolCallOutputDecoder truncated(fixed, 64);
            (void)feed(truncated, std::string_view(two).substr(0, cut));
            const auto output = truncated.finish(reason);
            require(output.tool_calls.size() == (cut >= call("2").size() ? 1 : 0),
                    "interruption lost a complete call");
        }
    const auto seed = call("你好").substr(0, call("你好").size() - 20);
    frontend::ToolCallOutputDecoder continuation(automatic, 64);
    continuation.initialize_continuation(seed);
    auto match = frontend::compile_tool_grammar(compiled, *automatic, kToolCall, {}, tokens(seed));
    (void)feed(continuation, call("你好"), seed.size());
    require(continuation.finish().tool_calls.size() == 1, "continuation did not complete the call");
    // A nullable string (OpenAI strict mode's optional field: a type list of string and null, or an anyOf /
    // oneOf of strings and null) is raw text, as a string is; the text `null` reads as JSON null (BX-06).
    for (const Json& nullable :
         {Json{{"type", {"string", "null"}}},
          Json{{"anyOf", {{{"type", "string"}, {"maxLength", 100}}, {{"type", "null"}}}}},
          Json{{"oneOf", {{{"type", "null"}}, {{"type", "string"}}}}}}) {
        const auto bound = contract(schema(nullable), true, required);
        require(accepts(compiled, *bound, call("src/main.cpp")) && accepts(compiled, *bound, call("null")),
                ("a nullable string refused raw text or null: " + nullable.dump()).c_str());
        frontend::ToolCallOutputDecoder text_decoder(bound, 64);
        (void)feed(text_decoder, call("src/main.cpp"));
        require(Json::parse(text_decoder.finish().tool_calls.at(0).arguments_json)["x"] == "src/main.cpp",
                ("a nullable string's text changed: " + nullable.dump()).c_str());
        frontend::ToolCallOutputDecoder null_decoder(bound, 64);
        (void)feed(null_decoder, call("null"));
        require(Json::parse(null_decoder.finish().tool_calls.at(0).arguments_json)["x"].is_null(),
                ("a nullable string's null was not null: " + nullable.dump()).c_str());
    }
    // IC-D270: a length bound compiles nothing, so its size costs nothing. Unrolled into a grammar, one of 1,000 characters took
    // minutes with a real vocabulary and one above 5,000 was refused.
    for (const std::size_t most : {std::size_t{1000}, std::size_t{100000}}) {
        for (const Json& long_text : {Json{{"type", "string"}, {"minLength", 3}, {"maxLength", most}},
                                      Json{{"anyOf", {{{"type", "string"}, {"minLength", 5}, {"maxLength", most}}, {{"type", "null"}}}}}}) {
            const auto bound  = contract(schema(long_text), true, required);
            const auto session = frontend::compile_tool_grammar(compiled, *bound, kToolCall, {}, {}, {}, infernix::text::GrammarCompiler::Compile::Deferred);
            require(!session->pending(), "a length bound left something to compile");
            const std::string full(most, 'x');
            require(accepts(compiled, *bound, call(full)) && !accepts(compiled, *bound, call(full + 'x')), "a long string's upper bound");
            require(accepts(compiled, *bound, call("12345")) && !accepts(compiled, *bound, call("12")), "a long string's lower bound");
            require(accepts(compiled, *bound, call("null")) == true, "four letters are a string, or null");
        }
    }
    // A nullable string's enum or const keeps its members (NInfer #425's status filter, its anyOf
    // form, Pydantic's Optional[Status] through a reference): the grammar takes the members and the
    // text `null`, which reads as JSON null, and refuses other text. Bounds or a pattern that refuse
    // the four characters still leave `null` to the grammar.
    const auto decodes = [](const auto& bound, std::string_view text) {
        frontend::ToolCallOutputDecoder decoder(bound, 64);
        (void)feed(decoder, call(text));
        return Json::parse(decoder.finish().tool_calls.at(0).arguments_json)["x"];
    };
    const Json statuses = Json::array({"pending", "completed"});
    Json referenced = schema({{"anyOf", {{{"$ref", "#/$defs/Status"}}, {{"type", "null"}}}}});
    referenced["$defs"] = {{"Status", {{"type", "string"}, {"enum", statuses}}}};
    for (const Json& parameters :
         {schema({{"type", {"string", "null"}}, {"enum", {"pending", "completed", nullptr}}}),
          schema({{"anyOf", {{{"type", "string"}, {"enum", statuses}}, {{"type", "null"}}}}}),
          referenced}) {
        const auto bound = contract(parameters, true, required);
        require(accepts(compiled, *bound, call("pending")) &&
                    accepts(compiled, *bound, call("completed")) &&
                    accepts(compiled, *bound, call("null")) &&
                    !accepts(compiled, *bound, call("other")) &&
                    !accepts(compiled, *bound, call("Pending")),
                ("a nullable enum refused a member or null, or admitted other text: " +
                 parameters.dump())
                    .c_str());
        require(decodes(bound, "pending") == "pending" && decodes(bound, "null").is_null(),
                ("a nullable enum's member or null decoded wrongly: " + parameters.dump()).c_str());
    }
    for (const auto& [parameters, text, refused] :
         {std::tuple{schema({{"type", {"string", "null"}}, {"maxLength", 2}}), "ab", "abc"},
          std::tuple{schema({{"type", {"string", "null"}}, {"pattern", "^[0-9]+$"}}), "12", "ab"}}) {
        const auto bound = contract(parameters, true, required);
        require(accepts(compiled, *bound, call(text)) && accepts(compiled, *bound, call("null")) &&
                    !accepts(compiled, *bound, call(refused)),
                ("a bounded nullable string refused null: " + parameters.dump()).c_str());
        require(decodes(bound, "null").is_null() && decodes(bound, text) == text,
                ("a bounded nullable string decoded wrongly: " + parameters.dump()).c_str());
    }
    // A nullable string in a parameter object that is not the schema document's root: beside a property
    // prepare_json_schema normalizes (numeric bounds, an allOf of two; the normalized root is a reference to a
    // definition), or in an object the root reaches through a reference or a single allOf. The nullable string
    // stays raw text and the other property keeps its domain.
    const auto with_count = [](const Json& count) {
        return Json{{"type", "object"},
                    {"properties", {{"x", {{"type", {"string", "null"}}}}, {"n", count}}},
                    {"required", {"x", "n"}},
                    {"additionalProperties", false}};
    };
    const auto call_with = [](std::string_view x, std::string_view n, std::string_view child = {}) {
        std::string text = "<tool_call>\n<function=call>\n<parameter=x>\n" + std::string(x) +
                           "\n</parameter>\n<parameter=n>\n" + std::string(n) + "\n</parameter>\n";
        if (!child.empty()) text += "<parameter=child>\n" + std::string(child) + "\n</parameter>\n";
        return text + "</function>\n</tool_call>";
    };
    const auto arguments_of = [](const auto& bound, const std::string& text) {
        frontend::ToolCallOutputDecoder decoder(bound, 64);
        (void)feed(decoder, text);
        return Json::parse(decoder.finish().tool_calls.at(0).arguments_json);
    };
    const Json small{{"type", "integer"}, {"enum", {1, 2, 3}}};
    for (const auto& [parameters, fits, refused] :
         {std::tuple{with_count({{"type", "integer"}, {"minimum", 1}, {"maximum", 9}}), "5", "10"},
          std::tuple{with_count({{"allOf", {{{"type", "integer"}}, {{"maximum", 9}}}}}), "5", "10"},
          std::tuple{Json{{"$ref", "#/$defs/Parameters"}, {"$defs", {{"Parameters", with_count(small)}}}},
                     "2", "4"},
          std::tuple{Json{{"allOf", {with_count(small)}}}, "2", "4"}}) {
        const auto bound = contract(parameters, true, required);
        require(accepts(compiled, *bound, call_with("a.txt", fits)) &&
                    accepts(compiled, *bound, call_with("null", fits)) &&
                    !accepts(compiled, *bound, call_with("a.txt", refused)),
                ("a nullable string beside a normalized or referenced object lost its text, its null "
                 "or the other property's domain: " + parameters.dump())
                    .c_str());
        require(arguments_of(bound, call_with("null", fits)) ==
                        Json{{"x", nullptr}, {"n", std::stoi(fits)}} &&
                    arguments_of(bound, call_with("a.txt", fits))["x"] == "a.txt",
                ("a nullable string beside a normalized or referenced object decoded wrongly: " +
                 parameters.dump())
                    .c_str());
    }
    // A recursive value shares the normalized root's definition: its nullable string is JSON there, and
    // null stays null (the raw-text rewrite is the parameter object's alone).
    Json recursive = with_count({{"type", "integer"}, {"maximum", 9}});
    recursive["properties"]["child"] = {{"anyOf", {{{"$ref", "#"}}, {{"type", "null"}}}}};
    recursive["required"].push_back("child");
    const auto shared = contract(recursive, true, required);
    const std::string inner_null = call_with("null", "1", R"({"x": null, "n": 2, "child": null})");
    require(accepts(compiled, *shared, inner_null) &&
                accepts(compiled, *shared, call_with("a", "1", R"({"x": "b", "n": 2, "child": null})")) &&
                !accepts(compiled, *shared, call_with("a", "1", R"({"x": b, "n": 2, "child": null})")),
            "a recursive value's nullable string lost its JSON reading beside the raw parameter");
    require(arguments_of(shared, inner_null) ==
                Json{{"x", nullptr}, {"n", 1}, {"child", {{"x", nullptr}, {"n", 2}, {"child", nullptr}}}},
            "a recursive value's null decoded wrongly beside the raw parameter");
    // The string "null" beside null has no raw text of its own.
    for (const Json& ambiguous :
         {schema({{"type", {"string", "null"}}, {"enum", {"null", "a", nullptr}}}),
          schema({{"anyOf", {{{"const", "null"}}, {{"type", "null"}}}}})}) {
        bool refused = false;
        try {
            (void)contract(ambiguous, true, required);
        } catch (const infernix::RequestError&) { refused = true; }
        require(refused, ("the string \"null\" beside null was accepted: " + ambiguous.dump()).c_str());
    }
    // A string mixed with another JSON value type stays ambiguous.
    bool rejected = false;
    try {
        (void)contract(schema({{"anyOf", {{{"type", "string"}}, {{"type", "integer"}}}}}), true, required);
    } catch (const infernix::RequestError&) { rejected = true; }
    require(rejected, "ambiguous string and integer representation accepted");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--probe") {
            auto compiled = compiler();
            std::string line;
            while (std::getline(std::cin, line)) {
                Json response;
                try {
                    const auto input = Json::parse(line);
                    infernix::ToolChoice choice;
                    choice.mode           = infernix::ToolChoiceMode::Required;
                    auto bound            = contract(input.at("schema"), true, choice);
                    response["accepted"]  = Json::array();
                    response["arguments"] = Json::array();
                    for (const auto& text : input.at("candidates")) {
                        bool allowed = accepts(compiled, *bound, text.get<std::string>());
                        response["accepted"].push_back(allowed);
                        if (allowed) {
                            frontend::ToolCallOutputDecoder decode(bound, 64);
                            (void)feed(decode, text.get<std::string>());
                            response["arguments"].push_back(
                                Json::parse(decode.finish().tool_calls[0].arguments_json));
                        } else
                            response["arguments"].push_back(nullptr);
                    }
                } catch (const std::exception& error) { response = {{"error", error.what()}}; }
                std::cout << response.dump() << '\n';
            }
        } else {
            run();
            std::cout << "tool constraints passed\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
