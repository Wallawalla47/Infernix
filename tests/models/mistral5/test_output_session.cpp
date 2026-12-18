// Mistral 5's output session (models/mistral5/frontend/output_session.h) on a synthetic tokenizer (CPU only, no
// artifact): channels and calls through the Engine's round transactions, stop strings (not matching a call's text), a
// limit cutting an open call, the thinking budget's control, the reasoning bans, a discarded preview, raw output, the
// capacity a budget needs, and rounds of several tokens giving the one-token rounds' reply.

#include "models/mistral5/frontend/output_session.h"

#include "runtime/contract/execution.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <memory>
#include <optional>
#include <string>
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

// Ordinary tokens 0..9, then the reply's control tokens.
enum : TokenId {
    kHello = 0, kStop = 1, kR = 2, kA = 3, kBad = 4, kEmpty = 5, kX1 = 6, kX = 7, kArgsOpen = 8, kArgsClose = 9,
    kThink = 20, kThinkEnd = 21, kCalls = 22, kArgs = 23, kEos = 24,
};

std::shared_ptr<const infernix::text::Tokenizer> make_tokenizer() {
    Json vocab = Json::object();
    const char* words[] = {"Hello", "STOP", "r", "a", "bad", "{}", "{\"x\":1}", "x", "{\"x\"", ":1}"};
    for (int id = 0; id < 10; ++id) { vocab[words[id]] = id; }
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
    bool tolerant = false;
    bool raw = false;
    std::optional<std::uint32_t> budget;
    std::vector<std::string> stops;
};

m5::OutputSession make_session(const Options& o) {
    static const auto tokenizer = make_tokenizer();
    m5::OutputSession::Settings s;
    s.tokenizer        = tokenizer;
    s.markers          = {.think = kThink, .think_end = kThinkEnd, .tool_calls = kCalls, .args = kArgs, .eos = kEos};
    s.policy.token_ids = {kEos};
    for (const auto& stop : o.stops) { s.policy.strings.push_back({.text = stop}); }
    s.output.raw       = o.raw;
    s.thinking.budget  = o.budget;
    s.thinking_control = std::make_shared<const std::vector<TokenId>>(std::vector<TokenId>{kThinkEnd});
    auto rules         = std::make_shared<m5::ReplyRules>();
    rules->calls       = o.calls && !o.raw;
    rules->names       = {"a"};
    rules->tolerant    = o.tolerant;
    s.rules            = rules;
    return m5::OutputSession(std::move(s));
}

struct Turn {
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;
    std::vector<infernix::GeneratedToolCall> calls;
    std::optional<std::string> matched;
};

// Rounds of `round` tokens; `limit` is the turn's output budget (a turn that reaches it ends there).
Turn run(m5::OutputSession& session, const std::vector<TokenId>& ids, std::size_t round = 1, std::uint32_t limit = 1000) {
    Turn turn;
    const auto take = [&](const m5::PublishedOutput& output) {
        for (const auto& delta : output) {
            (delta.channel == OutputChannel::Reasoning ? turn.reasoning : turn.content) += delta.text;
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
    turn.calls   = session.take_tool_calls();
    turn.matched = session.matched_stop_string();
    return turn;
}

} // namespace

int main() {
    try {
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
