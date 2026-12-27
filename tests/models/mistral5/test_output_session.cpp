// Mistral 5's output session (models/mistral5/frontend/output_session.h) on a synthetic tokenizer (CPU only, no
// artifact): channels and calls through the Engine's round transactions, stop strings (not matching a call's text), a
// limit cutting an open call, the thinking budget's control, the reasoning bans, a discarded preview, raw output, the
// capacity a budget needs, the reasoning-loop guard, and rounds of several tokens giving the one-token rounds' reply;
// on the constrained route calls published as they are written, in the pieces a client can take.

#include "models/mistral5/frontend/output_session.h"

#include "runtime/contract/execution.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace m5 = infernix::models::mistral5;
using infernix::FinishReason;
using infernix::OutputChannel;
using infernix::TokenId;
using Json = nlohmann::json;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

// Ordinary tokens 0..11, then the reply's control tokens.
enum : TokenId {
    kHello = 0, kStop = 1, kR = 2, kA = 3, kBad = 4, kEmpty = 5, kX1 = 6, kX = 7, kArgsOpen = 8, kArgsClose = 9, kBreak = 10, kQuote = 11,
    kThink = 20, kThinkEnd = 21, kCalls = 22, kArgs = 23, kEos = 24,
};

std::shared_ptr<const infernix::text::Tokenizer> make_tokenizer() {
    Json vocab = Json::object();
    // The last but one is a line break in the byte-level alphabet.
    const char* words[] = {"Hello", "STOP", "r", "a", "bad", "{}", "{\"x\":1}", "x", "{\"x\"", ":1}", "\xC4\x8A", "\""};
    for (int id = 0; id < 12; ++id) { vocab[words[id]] = id; }
    Json added = Json::array();
    const char* controls[] = {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"};
    for (int i = 0; i < 5; ++i) {
        added.push_back({{"id", 20 + i}, {"content", controls[i]}, {"single_word", false}, {"lstrip", false},
                         {"rstrip", false}, {"normalized", false}, {"special", true}});
    }
    const Json tokenizer = {{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                            {"added_tokens", added}};
    return std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
        .tokenizer_json        = tokenizer.dump(),
        .tokenizer_config_json = R"({"added_tokens_decoder": {}})",
        .generation_config_json = R"({"eos_token_id": 24})",
        .pipeline              = infernix::text::TokenizerPipeline::Inkling});
}

struct Options {
    bool calls = false;
    bool constrained = false;
    bool tolerant = false;
    bool raw = false;
    bool json_answer = false;
    std::optional<std::uint32_t> budget;
    std::vector<std::string> stops;
    infernix::ReasoningLoopAction loop = infernix::ReasoningLoopAction::Off;
};

m5::OutputSession make_session(const Options& o) {
    static const auto tokenizer = make_tokenizer();
    m5::OutputSession::Settings s;
    s.tokenizer        = tokenizer;
    s.markers          = {.think = kThink, .think_end = kThinkEnd, .tool_calls = kCalls, .args = kArgs, .eos = kEos};
    s.policy.token_ids = {kEos};
    for (const auto& stop : o.stops) { s.policy.strings.push_back({.text = stop}); }
    s.output.raw       = o.raw;
    s.json_answer      = o.json_answer;
    s.thinking.budget  = o.budget;
    s.thinking.loop    = o.loop;
    s.thinking_control = std::make_shared<const std::vector<TokenId>>(std::vector<TokenId>{kThinkEnd});
    auto rules         = std::make_shared<m5::ReplyRules>();
    rules->calls       = o.calls && !o.raw;
    rules->names       = {"a"};
    rules->tolerant    = o.tolerant;
    rules->constrained = o.constrained;
    s.rules            = rules;
    return m5::OutputSession(std::move(s));
}

struct Turn {
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;
    std::vector<infernix::GeneratedToolCall> calls;
    std::vector<infernix::ToolCallDelta> steps; // the calls as a stream received them, one entry a call
    std::size_t pieces = 0;                     // the steps that brought them
    std::optional<std::string> matched;
    std::uint32_t used = 0; // tokens the session accepted
};

// Rounds of `round` tokens; `limit` is the turn's output budget (a turn that reaches it ends there).
Turn run(m5::OutputSession& session, const std::vector<TokenId>& ids, std::size_t round = 1, std::uint32_t limit = 1000) {
    Turn turn;
    const auto take = [&](const m5::PublishedOutput& output) {
        for (const auto& delta : output) {
            (delta.channel == OutputChannel::Reasoning ? turn.reasoning : turn.content) += delta.text;
        }
        for (const auto& step : output.tool_calls()) {
            ++turn.pieces;
            const bool opens = step.index == turn.steps.size();
            // As the protocol encoders take them (OpenAIChatStream::tool_call_delta).
            check(opens ? !step.name.empty() : step.name.empty() && step.index + 1U == turn.steps.size() && !turn.steps.back().complete,
                  "a call's steps come in order, the name first");
            if (opens) {
                turn.steps.push_back(step);
            } else if (!turn.steps.empty()) {
                turn.steps.back().arguments += step.arguments;
                turn.steps.back().complete = step.complete;
            }
        }
    };
    std::uint32_t used = 0;
    for (std::size_t at = 0; at < ids.size();) {
        const std::size_t n = std::min(round, ids.size() - at);
        const std::vector<TokenId> tokens(ids.begin() + static_cast<std::ptrdiff_t>(at),
                                          ids.begin() + static_cast<std::ptrdiff_t>(at + n));
        const auto decision = session.preview_model(tokens, limit - used, FinishReason::OutputLimit);
        take(session.commit_preview());
        used += decision.accepted_tokens;
        at += decision.accepted_tokens;
        if (decision.finished()) {
            turn.finish = decision.finish_reason;
            break;
        }
    }
    turn.used    = used;
    turn.calls   = session.take_tool_calls();
    turn.matched = session.matched_stop_string();
    return turn;
}

// Constrained calls: every way of cutting the turn into rounds sends the same calls, whole pieces at a time, and the turn's
// own calls are what was sent. A cut call stays out of the turn's calls and of its text.
void test_constrained_calls() {
    const Options o{.calls = true, .constrained = true};
    const std::vector<TokenId> two = {kThink, kR, kThinkEnd, kHello, kBreak, kCalls, kA, kArgs, kBreak, kArgsOpen, kArgsClose, kBreak,
                                      kCalls, kA, kArgs, kEmpty, kEos};
    for (std::size_t round = 1; round <= two.size(); ++round) {
        auto session         = make_session(o);
        const Turn turn      = run(session, two, round);
        const std::string at = " in rounds of " + std::to_string(round);
        check(turn.reasoning == "r" && turn.content == "Hello" && turn.finish == FinishReason::StopToken, "the text before the calls" + at);
        check(turn.calls.size() == 2 && turn.steps.size() == 2, "two calls" + at);
        for (std::size_t i = 0; i < std::min(turn.calls.size(), turn.steps.size()); ++i) {
            check(turn.steps[i].complete && turn.steps[i].name == turn.calls[i].name && turn.steps[i].arguments == turn.calls[i].arguments_json,
                  "a call is what its steps say" + at);
        }
        if (turn.calls.size() == 2) {
            check(turn.calls[0].name == "a" && turn.calls[0].arguments_json == "{\"x\":1}" && turn.calls[1].arguments_json == "{}", "the calls" + at);
        }
        if (round == 1) { check(turn.pieces == 7, "name, two pieces and the end of one call, then name, piece and end of the other: " + std::to_string(turn.pieces)); }
    }
    for (const std::uint32_t limit : {2U, 3U, 4U}) { // cut in the name, before the arguments, inside them
        auto session    = make_session(o);
        const Turn turn = run(session, {kHello, kCalls, kA, kArgs, kArgsOpen, kArgsClose, kEos}, 1, limit + 1U);
        check(turn.finish == FinishReason::OutputLimit && turn.calls.empty() && turn.content == "Hello",
              "a cut call is no call and no text: [" + turn.content + "]");
        check(turn.steps.size() == (limit >= 3 ? 1U : 0U) && (turn.steps.empty() || !turn.steps[0].complete), "what was sent of it stays open");
    }
    { // cut right behind the arguments: a client has all of the call, and so does the turn
        auto session    = make_session(o);
        const Turn turn = run(session, {kHello, kCalls, kA, kArgs, kArgsOpen, kArgsClose, kBreak, kEos}, 1, 6U);
        check(turn.finish == FinishReason::OutputLimit && turn.calls.size() == 1 && turn.steps.size() == 1 && turn.steps[0].complete &&
                  turn.steps[0].arguments == turn.calls[0].arguments_json && turn.content == "Hello",
              "a call cut behind its whole arguments is one");
    }
    // Cut anywhere in a second call, the first one stays and nothing of the second becomes text.
    for (const std::uint32_t limit : {13U, 14U, 15U}) {
        auto session         = make_session(o);
        const Turn turn      = run(session, two, 1, limit);
        const std::string at = " at " + std::to_string(limit) + " tokens";
        check(turn.finish == FinishReason::OutputLimit && turn.content == "Hello" && turn.calls.size() == 1 && turn.calls[0].arguments_json == "{\"x\":1}",
              "a second call cut is no call and no text" + at + ": [" + turn.content + "]");
        check(turn.steps.size() == (limit == 15 ? 2U : 1U) && !turn.steps.empty() && turn.steps[0].complete && (limit != 15 || !turn.steps[1].complete),
              "what was sent of the second call stays open" + at);
    }
    auto free       = make_session({.calls = true});
    const Turn turn = run(free, two);
    check(turn.steps.empty() && turn.calls.size() == 2, "a free turn's calls arrive whole");
}

// A call that only repeats itself ends as at the output's limit, at one token whatever the rounds: it is text, the calls before it stay.
void test_repeated_call_text() {
    std::vector<TokenId> ids{kCalls, kA, kArgs, kX1, kCalls, kA, kArgs, kArgsOpen};
    ids.insert(ids.end(), 20000, kBad);
    std::uint32_t alone = 0;
    for (const std::size_t round : {1U, 7U, 300U}) {
        for (const bool tolerant : {false, true}) {
            auto session    = make_session({.calls = true, .tolerant = tolerant});
            const Turn turn = run(session, ids, round, 100000);
            if (alone == 0) { alone = turn.used; }
            check(turn.finish == FinishReason::OutputLimit && turn.used == alone && alone < 3200 && turn.calls.size() == 1 &&
                      session.tool_call_parse_diagnostics().repeated_call_text,
                  "a call that repeats itself (round " + std::to_string(round) + "): " + std::to_string(turn.used));
        }
    }
    // A constrained one goes out as it is written: what a client has of it stays open, and none of it is text.
    ids.resize(8);
    ids.insert(ids.end(), 20000, kBreak);
    alone = 0;
    for (const std::size_t round : {1U, 7U, 300U}) {
        auto session    = make_session({.calls = true, .constrained = true});
        const Turn turn = run(session, ids, round, 100000);
        if (alone == 0) { alone = turn.used; }
        check(turn.finish == FinishReason::OutputLimit && turn.used == alone && alone < 9000 && turn.calls.size() == 1 && turn.content.empty() &&
                  turn.steps.size() == 2 && turn.steps[0].complete && !turn.steps[1].complete && session.tool_call_parse_diagnostics().repeated_call_text,
              "a constrained call that repeats itself (round " + std::to_string(round) + "): " + std::to_string(turn.used));
    }
    auto answer = make_session({.calls = true});
    check(run(answer, std::vector<TokenId>(5000, kBad), 1, 100000).finish == FinishReason::None, "an answer that repeats itself is not a call's");
}

// So does a string of a JSON answer, at one token whatever the rounds.
void test_repeated_answer_text() {
    std::vector<TokenId> ids{kQuote};
    ids.insert(ids.end(), 20000, kHello);
    std::uint32_t alone = 0;
    for (const std::size_t round : {1U, 7U, 300U}) {
        auto session    = make_session({.json_answer = true});
        const Turn turn = run(session, ids, round, 100000);
        if (alone == 0) { alone = turn.used; }
        check(turn.finish == FinishReason::OutputLimit && turn.used == alone && alone < 3200 && !turn.content.empty() &&
                  session.tool_call_parse_diagnostics().repeated_answer_text,
              "a JSON string that repeats itself (round " + std::to_string(round) + "): " + std::to_string(turn.used));
    }
}

// The reasoning-loop guard. `r` over and over is one periodic word: the tail is full after 2,048 characters, and the
// guard reads it every 512 reasoning tokens.
void test_loop_guard() {
    using Action = infernix::ReasoningLoopAction;
    using infernix::runtime::ContinuationAction;
    std::vector<TokenId> looping{kThink};
    looping.insert(looping.end(), 3000, kR);
    std::vector<TokenId> varied{kThink};
    unsigned state = 7;
    for (int i = 0; i < 4000; ++i) {
        state = state * 1103515245U + 12345U;
        varied.push_back((state >> 16) % 3 == 0 ? kR : (state >> 16) % 3 == 1 ? kA : kBad);
    }
    // Feeds `ids` until the turn ends or asks for the control; returns the last decision and the tokens taken.
    const auto feed = [](m5::OutputSession& s, const std::vector<TokenId>& ids, std::size_t round, std::uint32_t limit,
                         bool discard = false) {
        std::pair<infernix::runtime::OutputDecision, std::uint32_t> last{};
        for (std::size_t at = 0; at < ids.size();) {
            const std::size_t n = std::min(round, ids.size() - at);
            const std::span<const TokenId> tokens(ids.data() + at, n);
            if (discard) {
                (void)s.preview_model(tokens, limit - last.second, FinishReason::OutputLimit);
                s.discard_preview();
            }
            last.first = s.preview_model(tokens, limit - last.second, FinishReason::OutputLimit);
            (void)s.commit_preview();
            last.second += last.first.accepted_tokens;
            at += last.first.accepted_tokens;
            if (last.first.finished() || last.first.continuation == ContinuationAction::ApplyTargetControl) { break; }
        }
        return last;
    };
    for (const std::size_t round : {1U, 7U, 128U}) {
        for (const bool raw : {false, true}) {
            auto session             = make_session({.raw = raw, .loop = Action::Stop});
            const auto [last, taken] = feed(session, looping, round, 100000);
            const auto stats         = session.thinking_stats();
            check(last.finish_reason == FinishReason::OutputLimit && stats.loop_detected && stats.loop_coverage == 1.0F &&
                      stats.loop_thinking_tokens >= 2048 && stats.loop_thinking_tokens < 2048 + round &&
                      taken == stats.loop_thinking_tokens + 1 && !stats.applied,
                  "stop ends a looping reasoning at a check (round " + std::to_string(round) + (raw ? ", raw)" : ")"));
        }
    }
    // Rounds as the Engine licenses them end at the check, so the guard acts at one token whatever their width.
    for (const bool raw : {false, true}) {
        const auto fires = [&](std::size_t width) {
            auto s = make_session({.raw = raw, .loop = Action::Stop});
            for (std::size_t at = 0; at < looping.size();) {
                const std::size_t n = std::min({width, looping.size() - at, static_cast<std::size_t>(s.model_token_budget_remaining(100000))});
                const auto step     = s.preview_model(std::span(looping).subspan(at, n), 100000, FinishReason::OutputLimit);
                (void)s.commit_preview();
                at += step.accepted_tokens;
                if (step.finished()) { return at; }
            }
            return std::size_t{0};
        };
        const std::size_t alone = fires(1);
        check(alone != 0 && fires(3) == alone && fires(7) == alone && fires(100) == alone, "a round's width moved the loop guard");
    }
    // Discarded rounds leave the detector where it was.
    {
        auto plain = make_session({.loop = Action::Stop}), discarded = make_session({.loop = Action::Stop});
        check(feed(plain, looping, 7, 100000).second == feed(discarded, looping, 7, 100000, true).second,
              "a discarded round moved the loop guard");
    }
    for (const bool raw : {false, true}) {
        auto session = make_session({.raw = raw, .loop = Action::Conclude});
        const auto [last, taken] = feed(session, looping, 5, 100000);
        check(!last.finished() && last.continuation == ContinuationAction::ApplyTargetControl &&
                  session.model_token_budget_remaining(1000) == 0 && session.pending_control_tokens().size() == 1,
              "conclude asks for the closing control");
        const std::vector<TokenId> control{kThinkEnd};
        (void)session.preview_control(control, 1000);
        (void)session.commit_preview();
        const auto ban = session.reasoning_ban();
        check(session.thinking_stats().applied && session.thinking_stats().injected_tokens == 1 && ban.ends[0] == kThink,
              "a concluded loop may not reopen its reasoning");
        const Turn t = run(session, {kHello, kEos});
        check(t.content.starts_with("Hello") && t.finish == FinishReason::StopToken, "the answer after a concluded loop");
    }
    // No room for the control and one token: the turn ends instead.
    {
        auto probe = make_session({.loop = Action::Conclude});
        const auto fired = feed(probe, looping, 5, 100000).second;
        auto tight       = make_session({.loop = Action::Conclude});
        auto fits        = make_session({.loop = Action::Conclude});
        check(feed(tight, looping, 5, fired + 1).first.finish_reason == FinishReason::OutputLimit &&
                  !feed(fits, looping, 5, fired + 2).first.finished(),
              "conclude needs room for the control and one token");
    }
    // Off, varied reasoning, and a loop split by a closed block do not fire.
    {
        auto off = make_session({}), other = make_session({.loop = Action::Stop}), split = make_session({.loop = Action::Stop});
        std::vector<TokenId> blocks{kThink};
        blocks.insert(blocks.end(), 1500, kR);
        blocks.insert(blocks.end(), {kThinkEnd, kHello, kThink});
        blocks.insert(blocks.end(), 1100, kR);
        for (auto* s : {&off, &other, &split}) {
            const auto& ids = s == &off ? looping : s == &other ? varied : blocks;
            check(!feed(*s, ids, 9, 100000).first.finished() && !s->thinking_stats().loop_detected,
                  "the loop guard fired without a loop");
        }
    }
}

} // namespace

int main() {
    try {
        test_loop_guard();
        test_constrained_calls();
        test_repeated_call_text();
        test_repeated_answer_text();
        // Channels and the end token; rounds of 1, 2 and 5 tokens give one reply.
        for (const std::size_t round : {1U, 2U, 5U}) {
            auto session = make_session({});
            const Turn t = run(session, {kThink, kR, kThinkEnd, kHello, kEos}, round);
            check(t.reasoning == "r" && t.content == "Hello" && t.finish == FinishReason::StopToken,
                  "reasoning, content and the end token (round " + std::to_string(round) + ")");
        }
        // A call, whole, at the end token.
        {
            auto session = make_session({.calls = true});
            const Turn t = run(session, {kCalls, kA, kArgs, kArgsOpen, kArgsClose, kEos});
            check(t.calls.size() == 1 && t.calls[0].name == "a" && t.calls[0].arguments_json == "{\"x\":1}" &&
                      t.content.empty() && t.finish == FinishReason::StopToken,
                  "a call at the end token");
        }
        // A stop string in content ends the turn there; one in a call's text (a call that is not one) does not.
        {
            auto session = make_session({.stops = {"STOP"}});
            const Turn t = run(session, {kHello, kStop, kX});
            check(t.content == "Hello" && t.finish == FinishReason::StopString && t.matched == "STOP",
                  "a stop string in content");
        }
        {
            auto session = make_session({.calls = true, .stops = {"STOP"}});
            const Turn t = run(session, {kCalls, kBad, kArgs, kStop, kCalls, kA, kArgs, kEmpty, kEos});
            check(t.content == "[TOOL_CALLS]bad[ARGS]STOP" && t.finish == FinishReason::StopToken &&
                      t.calls.size() == 1 && t.calls[0].name == "a",
                  "a stop string does not match a call's text");
        }
        // A stop string that ends in white space, which the parser holds back until more text or the end: found at the end
        // token and at the limit as in the middle, and a longer one across its two parts.
        for (const auto& [stop, ids, content] :
             {std::tuple{std::string("\n"), std::vector<TokenId>{kHello, kBreak, kEos}, std::string("Hello")},
              std::tuple{std::string("\n\n"), std::vector<TokenId>{kHello, kBreak, kBreak, kEos}, std::string("Hello")},
              std::tuple{std::string("STOP\n"), std::vector<TokenId>{kHello, kStop, kBreak, kEos}, std::string("Hello")}}) {
            for (const bool limited : {false, true}) {
                auto session = make_session({.stops = {stop}});
                auto given   = ids;
                if (limited) { given.pop_back(); }
                const Turn t = run(session, given, 1, limited ? static_cast<std::uint32_t>(given.size()) : 1000);
                check(t.content == content && t.finish == FinishReason::StopString && t.matched == stop,
                      std::string("a stop string in the last white space, at ") + (limited ? "the limit" : "the end token"));
            }
        }
        {
            // The model has written the white space the parser holds: the turn ends at the token that completes the stop string,
            // not at the next text (more line breaks ran on to the limit) and before a tool call.
            for (const std::size_t round : {std::size_t{1}, std::size_t{8}}) {
                auto runs    = make_session({.stops = {"\n\n"}});
                const Turn r = run(runs, {kHello, kBreak, kBreak, kBreak, kBreak, kBreak, kEos}, round);
                check(r.content == "Hello" && r.finish == FinishReason::StopString && r.matched == "\n\n" && r.used == 3,
                      "a stop string of line breaks ends the turn at its last one (round " + std::to_string(round) + ")");
                auto calls   = make_session({.calls = true, .stops = {"\n\n"}});
                const Turn c = run(calls, {kHello, kBreak, kBreak, kCalls, kA, kArgs, kEmpty, kEos}, round);
                check(c.content == "Hello" && c.finish == FinishReason::StopString && c.calls.empty() && c.used == 3,
                      "a stop string of line breaks ends the turn before a call (round " + std::to_string(round) + ")");
                auto split   = make_session({.stops = {"Hello\n"}});
                const Turn s = run(split, {kX, kHello, kBreak, kHello, kEos}, round);
                check(s.content == "x" && s.finish == FinishReason::StopString && s.used == 3,
                      "a stop string over text and held white space (round " + std::to_string(round) + ")");
            }
        }
        {
            auto session = make_session({.stops = {"\n\n"}});
            const Turn t = run(session, {kHello, kBreak, kEos});
            check(t.content == "Hello\n" && t.finish == FinishReason::StopToken && !t.matched, "white space short of a stop string");
        }
        // A limit cuts an open call: it is text, even with whole arguments.
        {
            auto session = make_session({.calls = true});
            const Turn t = run(session, {kCalls, kA, kArgs, kX1}, 1, 4);
            check(t.calls.empty() && t.content == "[TOOL_CALLS]a[ARGS]{\"x\":1}" && t.finish == FinishReason::OutputLimit,
                  "a limit makes an open call text");
            check(session.tool_call_parse_diagnostics().fallback_reason ==
                      infernix::ToolCallParseFallbackReason::MalformedStructure,
                  "a cut call's reason");
        }
        // The thinking budget: two reasoning tokens, then the control ([/THINK]); [THINK] is banned after it.
        {
            auto session = make_session({.budget = 2U});
            check(session.model_token_budget_remaining(100) == 3, "the budget's licence before [THINK]");
            auto d = session.preview_model(std::vector<TokenId>{kThink, kR, kR}, 100, FinishReason::OutputLimit);
            (void)session.commit_preview();
            check(d.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
                  "the budget asks for the control");
            const auto ban = session.reasoning_ban();
            check(ban.close == kThinkEnd && ban.ends[0] == kEos, "reasoning open: [/THINK] closes, </s> banned");
            const auto pending = session.pending_control_tokens();
            check(pending.size() == 1 && pending[0] == kThinkEnd, "the pending control");
            d = session.preview_control(std::vector<TokenId>{kThinkEnd}, 97);
            (void)session.commit_preview();
            check(session.thinking_stats().applied && session.thinking_stats().injected_tokens == 1, "control applied");
            const auto after = session.reasoning_ban();
            check(after.close == kThink && after.ends[0] == kThink, "after the budget [THINK] is banned");
            const Turn t = run(session, {kHello, kEos});
            check(t.content == "Hello" && session.reasoning_tokens() == 3, "the answer after the control");
            check(session.thinking_stats().model_thinking_tokens == 2, "model thinking tokens");
        }
        // Capacity: a budget of 2 with a one-token control needs 2 + [THINK] + control + one token.
        {
            auto session = make_session({.budget = 2U});
            bool refused = false;
            try {
                session.validate_generation_capacity(4);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "a capacity below the budget's close is refused");
            session.validate_generation_capacity(5);
        }
        // A discarded preview leaves the committed reply as it was.
        {
            auto session = make_session({});
            (void)session.preview_model(std::vector<TokenId>{kHello}, 100, FinishReason::OutputLimit);
            (void)session.commit_preview();
            (void)session.preview_model(std::vector<TokenId>{kThink, kR, kThinkEnd}, 99, FinishReason::OutputLimit);
            session.discard_preview();
            const Turn t = run(session, {kX, kEos});
            check(t.reasoning.empty() && t.content == "x", "a discarded round leaves nothing");
        }
        // Raw output: every byte as content, the reasoning still counted.
        {
            auto session = make_session({.raw = true});
            const Turn t = run(session, {kThink, kR, kThinkEnd, kHello, kEos});
            check(t.content == "[THINK]r[/THINK]Hello" && t.reasoning.empty() && session.canonical_reasoning_tokens() == 2,
                  "raw output");
        }
        // Without callable tools a call is text.
        {
            auto session = make_session({});
            const Turn t = run(session, {kHello, kCalls, kA, kArgs, kEmpty, kEos});
            check(t.content == "Hello[TOOL_CALLS]a[ARGS]{}" && t.calls.empty(), "a call without tools is text");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " Mistral 5 output session checks failed\n";
        return 1;
    }
    std::cout << "Mistral 5 output session: channels, calls, stops, limits, budget, bans, preview, raw\n";
    return 0;
}
