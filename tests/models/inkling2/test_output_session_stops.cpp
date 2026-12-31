// Inkling 2's output session on a synthetic tokenizer (CPU only, no artifact): an answer stop string across the seam of
// adjacent visible blocks (RX-402), the licensed width of a maximal thinking cap (RX-400) and the finish reason when the
// thinking close does not fit (RX-403).

#include "models/inkling2/frontend/output_session.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using infernix::FinishReason;
using infernix::OutputChannel;
using infernix::TokenId;
namespace ink = infernix::models::inkling2;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

// Ordinary tokens 0..9 (hello ST OP tail x S T a b and a quote), then the framing tokens.
enum : TokenId {
    kHello = 0, kST = 1, kOP = 2, kTail = 3, kX = 4, kQuote = 9,
    kMessage = 10, kThinking = 11, kText = 12, kToolError = 13, kInvokeText = 14, kToolJson = 15, kEnd = 16, kTurnEnd = 17,
};

std::shared_ptr<const infernix::text::Tokenizer> make_tokenizer() {
    Json vocab = Json::object();
    const char* words[] = {"hello", "ST", "OP", "tail", "x", "S", "T", "a", "b", "\""};
    for (int id = 0; id < 10; ++id) { vocab[words[id]] = id; }
    Json added = Json::array();
    const char* framing[] = {"<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|content_tool_error|>",
                             "<|content_invoke_tool_text|>", "<|content_invoke_tool_json|>", "<|end_message|>",
                             "<|content_model_end_sampling|>"};
    for (int i = 0; i < 8; ++i) {
        added.push_back({{"id", 10 + i}, {"content", framing[i]}, {"single_word", false}, {"lstrip", false},
                         {"rstrip", false}, {"normalized", false}, {"special", true}});
    }
    const Json tokenizer = {{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                            {"added_tokens", added}};
    const std::string json   = tokenizer.dump();
    const std::string config = R"({"added_tokens_decoder": {}})";
    const std::string gen    = R"({"eos_token_id": 17})";
    return std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
        .tokenizer_json = json, .tokenizer_config_json = config, .generation_config_json = gen,
        .pipeline = infernix::text::TokenizerPipeline::Inkling});
}

ink::OutputSession::Settings settings(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer,
                                      bool stop_string, bool tools = false) {
    ink::OutputSession::Settings s;
    s.tokenizer           = tokenizer;
    s.markers.message_model = kMessage;
    s.markers.thinking      = kThinking;
    s.markers.content       = {kText, kToolError, kInvokeText};
    s.markers.tool_call     = kToolJson;
    s.markers.end_message   = kEnd;
    s.markers.end_of_turn   = kTurnEnd;
    s.policy.token_ids      = {kTurnEnd};
    if (stop_string) { s.policy.strings = {{.text = "STOP"}}; }
    s.thinking_control = std::make_shared<const std::vector<TokenId>>(std::vector<TokenId>{kEnd});
    if (tools) {
        auto names = std::make_shared<ink::ToolNames>();
        names->declared.insert("f");
        s.tools = std::move(names);
    }
    return s;
}

struct Turn {
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;
    std::size_t calls   = 0;
    std::optional<std::string> matched;
};

// One token a round; a turn that does not finish ends at its limit.
Turn run(ink::OutputSession& session, const std::vector<TokenId>& ids) {
    Turn turn;
    const auto take = [&](const ink::PublishedOutput& output) {
        for (const auto& delta : output) {
            (delta.channel == OutputChannel::Reasoning ? turn.reasoning : turn.content) += delta.text;
        }
    };
    bool finished = false;
    for (const TokenId id : ids) {
        const std::vector<TokenId> one{id};
        const auto decision = session.preview_model(one, 1U << 20, FinishReason::OutputLimit);
        take(session.commit_preview());
        if (decision.finished()) {
            turn.finish = decision.finish_reason;
            finished    = true;
            break;
        }
    }
    if (!finished) {
        (void)session.preview_terminal(FinishReason::OutputLimit);
        take(session.commit_preview());
        turn.finish = FinishReason::OutputLimit;
    }
    turn.calls   = session.take_tool_calls().size();
    turn.matched = session.matched_stop_string();
    return turn;
}

void stop_across_blocks(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer) {
    // `helloST` and `OPtail` as one block, and as two adjacent blocks (the second with its own header).
    const std::vector<TokenId> one = {kMessage, kText, kHello, kST, kOP, kTail, kEnd, kTurnEnd};
    const std::vector<TokenId> two = {kMessage, kText, kHello, kST, kEnd, kMessage, kText, kOP, kTail, kEnd, kTurnEnd};
    const std::vector<TokenId> mixed = {kMessage, kText, kHello, kST, kEnd, kMessage, kToolError, kOP, kTail, kEnd, kTurnEnd};
    for (const auto& ids : {one, two, mixed}) {
        ink::OutputSession session(settings(tokenizer, true));
        const Turn turn = run(session, ids);
        check(turn.finish == FinishReason::StopString, "stop string reported across the seam");
        check(turn.content == "hello", "content stops at the string: '" + turn.content + "'");
        check(turn.matched && *turn.matched == "STOP", "matched stop string");
    }

    {
        auto options = settings(tokenizer, true, true);
        options.notation_tools.push_back({.name = "f"});
        ink::OutputSession session(std::move(options));
        const Turn turn = run(session, two);
        check(turn.finish == FinishReason::StopString && turn.content == "hello", "notation probing lost the adjacent stop");
    }
    // A reasoning block between the halves is a real boundary: the held text publishes and nothing matches.
    {
        ink::OutputSession session(settings(tokenizer, true));
        const Turn turn = run(session, {kMessage, kText, kHello, kST, kEnd, kMessage, kThinking, kX, kEnd, kMessage, kText,
                                        kOP, kTail, kEnd, kTurnEnd});
        check(turn.finish == FinishReason::StopToken, "reasoning between: the turn runs to its end");
        check(turn.content == "helloSTOPtail", "reasoning between: content '" + turn.content + "'");
        check(turn.reasoning == "x", "reasoning between: reasoning");
    }
    // So is a recognised call block.
    {
        ink::OutputSession session(settings(tokenizer, true, true));
        const std::string body = R"({"name": "f", "args": {}})";
        // The call's body as one byte token each is unavailable; a call with an empty body is malformed text, which
        // still ends the held text before it and is never matched.
        (void)body;
        const Turn turn = run(session, {kMessage, kText, kHello, kST, kEnd, kMessage, kToolJson, kEnd, kMessage, kText, kOP,
                                        kTail, kEnd, kTurnEnd});
        check(turn.finish == FinishReason::StopToken, "call between: the turn runs to its end");
        check(turn.content == "helloSTOPtail", "call between: content '" + turn.content + "'");
    }
    // The end of the turn publishes the held text.
    {
        ink::OutputSession session(settings(tokenizer, true));
        const Turn turn = run(session, {kMessage, kText, kHello, kST, kEnd, kTurnEnd});
        check(turn.finish == FinishReason::StopToken && turn.content == "helloST", "turn end flushes: '" + turn.content + "'");
    }
    // And so does a limit.
    {
        ink::OutputSession session(settings(tokenizer, true));
        const Turn turn = run(session, {kMessage, kText, kHello, kST, kEnd});
        check(turn.finish == FinishReason::OutputLimit && turn.content == "helloST", "limit flushes: '" + turn.content + "'");
    }
}

void thinking_cap_width(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer) {
    const auto width = [&](std::uint32_t budget, std::uint32_t total, const std::vector<TokenId>& fed) {
        auto s            = settings(tokenizer, false);
        s.thinking.budget = budget;
        ink::OutputSession session(std::move(s));
        for (const TokenId id : fed) {
            const std::vector<TokenId> one{id};
            (void)session.preview_model(one, 1U << 20, FinishReason::OutputLimit);
            (void)session.commit_preview();
        }
        return session.model_token_budget_remaining(total);
    };
    constexpr std::uint32_t kMax = std::numeric_limits<std::uint32_t>::max();
    check(width(kMax, 128, {}) == 128, "maximal cap: a 128-token budget keeps its whole licence");
    check(width(kMax - 1U, 128, {}) == 128, "second-highest cap: a 128-token budget keeps its whole licence");
    check(width(kMax, 128, {kMessage, kThinking}) == 128, "maximal cap inside the reasoning block");
    check(width(5, 128, {}) == 6, "ordinary cap: the opener's position is licensed");
    check(width(5, 3, {}) == 3, "the total budget bounds the licence");
    check(width(5, 128, {kMessage, kThinking, kX, kX}) == 3, "inside the block only what is left of the cap");
}

void close_does_not_fit(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer) {
    const std::vector<TokenId> round = {kMessage, kThinking, kX, kX}; // a two-token cap reached after the header
    const auto decide = [&](std::uint32_t total, FinishReason limit) {
        auto s            = settings(tokenizer, false);
        s.thinking.budget = 2;
        ink::OutputSession session(std::move(s));
        return session.preview_model(round, total, limit);
    };
    // One position left: the control (one token) and a following token do not fit.
    for (const FinishReason limit : {FinishReason::OutputLimit, FinishReason::ContextCapacity}) {
        const auto decision = decide(5, limit);
        check(decision.finish_reason == limit, "insufficient room keeps the supplied limit reason");
    }
    // Exactly enough: the control is scheduled.
    const auto fits = decide(6, FinishReason::ContextCapacity);
    check(fits.finish_reason == FinishReason::None &&
              fits.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
          "exactly enough room schedules the forced control");
}

// A call that only repeats itself ends as at the output's limit.
void repeated_call_text(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer) {
    std::vector<TokenId> ids{kMessage, kToolJson};
    ids.insert(ids.end(), 20000, kHello);
    for (const bool constrained : {false, true}) { // a constrained turn's call is no text either
        auto chosen              = settings(tokenizer, false, true);
        chosen.constrained_calls = constrained;
        ink::OutputSession session(std::move(chosen));
        std::size_t used = 0;
        std::string content;
        while (used < ids.size()) {
            const auto step = session.preview_model(std::span(ids).subspan(used, std::min<std::size_t>(5, ids.size() - used)), 1U << 20, FinishReason::OutputLimit);
            for (const auto& delta : session.commit_preview()) { content += delta.text; }
            used += step.accepted_tokens;
            if (step.finished()) {
                check(step.finish_reason == FinishReason::OutputLimit, "a repeated call's finish reason");
                break;
            }
        }
        check(used < 2560 && !session.has_tool_calls() && content.empty() == constrained && session.tool_call_parse_diagnostics().repeated_call_text,
              "a call that repeats itself: " + std::to_string(used));
    }
}

// So does a string of a JSON answer; the same text with no such answer goes on.
void repeated_answer_text(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer) {
    std::vector<TokenId> ids{kMessage, kText, kQuote};
    ids.insert(ids.end(), 20000, kHello);
    for (const bool json : {true, false}) {
        auto chosen        = settings(tokenizer, false, false);
        chosen.json_answer = json;
        ink::OutputSession session(std::move(chosen));
        std::size_t used = 0;
        auto finish      = FinishReason::None;
        while (used < ids.size() && finish == FinishReason::None) {
            const auto step = session.preview_model(std::span(ids).subspan(used, std::min<std::size_t>(5, ids.size() - used)), 1U << 20, FinishReason::OutputLimit);
            (void)session.commit_preview();
            used += step.accepted_tokens;
            finish = step.finish_reason;
        }
        check(json ? used < 2560 && finish == FinishReason::OutputLimit : used == ids.size() && finish == FinishReason::None, "a JSON string that repeats itself: " + std::to_string(used));
        check(session.tool_call_parse_diagnostics().repeated_answer_text == json, "the end of a repeated JSON string is not reported");
    }
}

} // namespace

// --reasoning-loop: thinking that only repeats itself ends the turn (stop) or is closed by the control, after which the model may not think
// again (conclude); at one token whatever the rounds verify, and not where it does not repeat (PF-04).
void reasoning_loop(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer) {
    std::vector<TokenId> ids{kMessage, kThinking};
    for (int i = 0; i < 6000; ++i) { ids.push_back(i % 5 == 0 ? kHello : kX); } // one word that repeats: a periodic tail
    const auto drive = [&](infernix::ReasoningLoopAction action, std::uint32_t width) {
        auto guarded         = settings(tokenizer, false);
        guarded.thinking.loop = action;
        ink::OutputSession session(std::move(guarded));
        std::size_t at = 0;
        infernix::runtime::OutputDecision last;
        while (at < ids.size() && !last.finished() && session.pending_control_tokens().empty()) {
            const std::uint32_t most = std::min<std::uint32_t>(width, session.model_token_budget_remaining(1U << 20));
            const std::size_t take   = std::min<std::size_t>(most, ids.size() - at);
            last = session.preview_model(std::span<const TokenId>(ids).subspan(at, take), 1U << 20, FinishReason::OutputLimit);
            (void)session.commit_preview();
            at += last.accepted_tokens;
        }
        return std::pair(std::move(session), last);
    };
    std::uint32_t alone = 0;
    for (const std::uint32_t width : {1U, 3U, 8U, 100U}) {
        const auto [session, last] = drive(infernix::ReasoningLoopAction::Stop, width);
        const auto stats           = session.thinking_stats();
        check(last.finish_reason == FinishReason::OutputLimit && stats.loop_detected && !stats.applied, "stop ends a turn whose thinking loops");
        if (width == 1) { alone = stats.loop_thinking_tokens; }
        check(alone != 0 && stats.loop_thinking_tokens == alone, "a round's width moved the guard");
    }
    check(!drive(infernix::ReasoningLoopAction::Off, 8).first.thinking_stats().loop_detected, "the guard fired though it is off");
    auto [session, last] = drive(infernix::ReasoningLoopAction::Conclude, 8);
    check(!last.finished() && last.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl, "conclude asks for the control");
    const std::vector<TokenId> control(session.pending_control_tokens().begin(), session.pending_control_tokens().end());
    (void)session.preview_control(control, 1U << 20);
    (void)session.commit_preview();
    check(session.thinking_stats().applied && session.reasoning_ban().close == kThinking, "after it the turn thinks no more");
    const std::vector<TokenId> answer{kMessage, kText, kHello, kEnd, kTurnEnd};
    const auto end = session.preview_model(answer, 1U << 20, FinishReason::OutputLimit);
    (void)session.commit_preview();
    check(end.finish_reason == FinishReason::StopToken, "and it answers");

    // An answer behind a thinking block is drafted in whole rounds wherever the block ended, on a check of the guard too, and in the same
    // way however the rounds were cut.
    for (const std::uint32_t thought : {40U, 505U, 510U, 511U, 512U, 1020U}) {
        std::vector<TokenId> turn{kMessage, kThinking};
        for (std::uint32_t i = 0; i + 1 < thought; ++i) { turn.push_back(static_cast<TokenId>(i % 7 == 0 ? kHello : i % 3 == 0 ? kX : kQuote)); }
        turn.insert(turn.end(), {kEnd, kMessage, kText, kHello});
        std::uint32_t first = 0;
        for (const std::uint32_t width : {1U, 5U, 64U}) {
            auto guarded          = settings(tokenizer, false);
            guarded.thinking.loop = infernix::ReasoningLoopAction::Stop;
            ink::OutputSession answering(std::move(guarded));
            infernix::runtime::OutputDecision step;
            for (std::size_t at = 0; at < turn.size() && !step.finished(); at += step.accepted_tokens) {
                const std::uint32_t most = std::min<std::uint32_t>(width, answering.model_token_budget_remaining(1U << 20));
                step = answering.preview_model(std::span<const TokenId>(turn).subspan(at, std::min<std::size_t>(most, turn.size() - at)), 1U << 20,
                                               FinishReason::OutputLimit);
                (void)answering.commit_preview();
            }
            const std::uint32_t room = answering.model_token_budget_remaining(1U << 20);
            if (width == 1) { first = room; }
            check(!step.finished() && room >= 128 && room == first,
                  "an answer behind " + std::to_string(thought) + " tokens of thinking has rounds of " + std::to_string(room));
        }
    }
}

int main() {
    try {
        const auto tokenizer = make_tokenizer();
        stop_across_blocks(tokenizer);
        reasoning_loop(tokenizer);
        thinking_cap_width(tokenizer);
        close_does_not_fit(tokenizer);
        repeated_call_text(tokenizer);
        repeated_answer_text(tokenizer);
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "inkling2 output session stop/limit tests passed\n";
    return 0;
}
