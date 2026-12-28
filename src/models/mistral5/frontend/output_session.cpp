#include "models/mistral5/frontend/output_session.h"

#include "models/call_loop.h"
#include "models/output_text.h"
#include "models/reasoning_loop.h"
#include "models/turn_grammar.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Phase = ReplyParser::Phase;

// Everything one round's preview copies.
struct State {
    explicit State(std::shared_ptr<const ReplyRules> rules) : parser(std::move(rules)) {}
    ReplyParser parser;
    StopChannels channels;
    std::string raw_utf8; // raw output's incomplete code point
    bool terminal                            = false;
    std::uint32_t reasoning_tokens           = 0;
    std::uint32_t canonical_reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool control_pending                = false;
    bool applied                        = false; // the control closed the reasoning
    bool spent                          = false; // a reasoning block closed with the budget used up
    bool opened_content                 = false;
    bool opened_call                    = false;
    LoopGuard loop;
    CallLoopGuard call_loop; // over the turn's calls
    JsonAnswerLoopGuard answer_loop; // over a JSON answer's strings
};

} // namespace

class OutputSession::Impl {
public:
    explicit Impl(Settings settings) : s(std::move(settings)), committed(s.rules), preview(s.rules) {
        if (s.tokenizer == nullptr || s.rules == nullptr) {
            throw std::invalid_argument("Mistral 5 output session: no tokenizer or reply rules");
        }
        const OutputMarkers& k = s.markers;
        if (k.think < 0 || k.think_end < 0 || k.tool_calls < 0 || k.args < 0 || k.eos < 0) {
            throw std::invalid_argument("Mistral 5 output session: the tokenizer lacks a reply control token");
        }
        if (s.thinking.budget && *s.thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        // Raw output is one content channel without reasoning accounting: refused rather than ignored.
        if (s.output.raw) {
            if (s.thinking.budget) {
                throw std::invalid_argument("Mistral 5: a thinking budget needs split output; raw output does not "
                                            "count thinking");
            }
            for (const StopString& stop : s.policy.strings) {
                if (stop.channel == OutputChannel::Reasoning) {
                    throw std::invalid_argument("a reasoning stop string needs split output; raw output has one "
                                                "channel");
                }
            }
        }
        if (s.thinking_control == nullptr || s.thinking_control->empty() ||
            s.thinking_control->back() != s.markers.think_end) {
            throw std::invalid_argument("Mistral 5 output session: the thinking control must end with [/THINK]");
        }
        raw      = s.output.raw;
        preserve = s.output.raw || s.output.preserve_special_tokens;
    }

    [[nodiscard]] bool stop_token(TokenId token) const {
        return std::find(s.policy.token_ids.begin(), s.policy.token_ids.end(), token) != s.policy.token_ids.end();
    }

    [[nodiscard]] ReplyToken kind(TokenId token, bool special) const noexcept {
        if (token == s.markers.think) { return ReplyToken::Think; }
        if (token == s.markers.think_end) { return ReplyToken::ThinkEnd; }
        if (token == s.markers.tool_calls) { return ReplyToken::ToolCalls; }
        if (token == s.markers.args) { return ReplyToken::Args; }
        return special && !preserve ? ReplyToken::Special : ReplyToken::Text;
    }

    // One generated (or injected) token.
    void feed_token(State& state, TokenId token, PublishedOutput& emitted, std::uint32_t committed_tokens,
                    StopMatch* best) const {
        const text::DecodedTokenView decoded = s.tokenizer->decoded_token(token);
        const Phase before                   = state.parser.phase();
        ReplyText out;
        state.parser.step(kind(token, decoded.special), decoded.bytes, out);
        if (raw) { // every byte as written; the parser only follows the phases (for the reasoning count)
            state.raw_utf8.append(decoded.bytes);
            state.channels.feed(OutputChannel::Content, consume_generated_utf8(state.raw_utf8), s.policy, emitted,
                         committed_tokens, best);
            return;
        }
        const Phase after = state.parser.phase();
        // A call's text (a call that is not one) is the tool's data: no stop string matches it.
        static const StopPolicy kNoStops{};
        const bool call_text = before == Phase::Name || before == Phase::Args;
        for (const OutputDelta& delta : out.deltas) {
            if (delta.channel == OutputChannel::Content) { state.opened_content = true; }
            state.channels.feed(delta.channel, delta.text, call_text ? kNoStops : s.policy, emitted, committed_tokens,
                         call_text ? nullptr : best);
        }
        for (ToolCallDelta& step : out.calls) { emitted.append(std::move(step)); }
        // The parser holds the text's trailing white space, but the model has written it: a stop string that ends in it ends
        // the text here, before a tool call or more white space can follow. Read on a copy: the hold is fed when it publishes.
        if (best != nullptr && !call_text && !s.policy.strings.empty()) {
            if (const std::string_view held = state.parser.held(); !held.empty()) {
                StopChannels channels = state.channels;
                PublishedOutput ahead = emitted;
                channels.feed(after == Phase::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content, held, s.policy, ahead,
                              committed_tokens, best);
            }
        }
        if (before == Phase::Reasoning && after != Phase::Reasoning) {
            state.channels.flush(OutputChannel::Reasoning, emitted);
        }
        if ((before == Phase::Content || before == Phase::Text) && (after == Phase::Reasoning || after == Phase::Name)) {
            state.channels.flush(OutputChannel::Content, emitted); // reasoning or a call ends the adjacent text
        }
        if (after == Phase::Name && before != Phase::Name) { state.opened_call = true; }
    }

    // The turn ends: `turn_ended` (its end token) closes an open call; a limit makes it text, a cancellation drops it. The parser
    // held the text's last white space until here: with `stops` a stop string in it still ends the text there (true).
    bool terminalize(State& state, PublishedOutput& emitted, bool turn_ended, bool stops = true, bool cancelled = false) const {
        ReplyText out;
        const Phase before = state.parser.phase();
        stops              = stops && before != Phase::Name && before != Phase::Args; // a call's text matches none
        StopMatch match;
        state.parser.finish(out, turn_ended, cancelled);
        if (raw) {
            if (!state.raw_utf8.empty()) {
                state.raw_utf8.clear();
                state.channels.feed(OutputChannel::Content, kUtf8Replacement, s.policy, emitted, 0, nullptr);
            }
        } else {
            for (const OutputDelta& delta : out.deltas) {
                state.channels.feed(delta.channel, delta.text, s.policy, emitted, 0, stops ? &match : nullptr);
            }
            for (ToolCallDelta& step : out.calls) { emitted.append(std::move(step)); }
        }
        state.terminal = true;
        if (match.found) {
            stop_at(state, match, emitted);
            return true;
        }
        state.channels.flush(OutputChannel::Reasoning, emitted);
        state.channels.flush(OutputChannel::Content, emitted);
        return false;
    }

    // The text ends at a stop string: calls closed before it stay, an open one is cut.
    static void stop_at(State& state, StopMatch& match, PublishedOutput& emitted) {
        state.matched_stop_order = match.declaration_order;
        state.channels.drop();
        state.terminal = true;
        emitted        = std::move(match.output);
    }

    void begin_preview() {
        preview       = committed;
        preview_ready = false;
        preview_output.clear();
    }

    [[nodiscard]] bool guards(const State& state) const noexcept {
        return s.thinking.loop != ReasoningLoopAction::Off && !state.loop.detected && !state.applied;
    }

    // Raw output is guarded too, so the count is the parser's and not the published one.
    [[nodiscard]] bool loops(State& state) const {
        return guards(state) && state.parser.phase() == Phase::Reasoning && loop_history.loops(state.loop, state.canonical_reasoning_tokens);
    }

    Settings s;
    bool raw      = false;
    bool preserve = false;
    State committed;
    State preview;
    PublishedOutput preview_output;
    bool preview_ready                 = false;
    FinishReason preview_finish_reason = FinishReason::None;
    std::vector<GeneratedToolCall> tool_calls; // the terminal turn's calls
    LoopHistory loop_history;
    TurnGrammar grammar{s.grammar};
};

OutputSession::OutputSession() noexcept = default;
OutputSession::OutputSession(Settings settings) : impl_(std::make_unique<Impl>(std::move(settings))) {}
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining, FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (m.committed.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) { throw std::invalid_argument("cannot preview an empty generated-token round"); }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit && limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }
    m.begin_preview();
    State& state                              = m.preview;
    const std::optional<std::uint32_t> budget = m.s.thinking.budget;

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation = runtime::ContinuationAction::Decode) {
        m.grammar.accept(tokens.first(count));
        if (state.parser.cut_short()) { throw std::logic_error("Mistral 5: the turn's grammar let a call end before its arguments"); }
        m.preview_finish_reason = reason;
        m.preview_ready         = true;
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = reason, .continuation = continuation};
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count    = static_cast<std::uint32_t>(index + 1);
        const TokenId token = tokens[index];
        const bool in_reasoning = state.parser.phase() == Phase::Reasoning;
        if (in_reasoning) {
            ++state.canonical_reasoning_tokens;
            if (m.guards(state)) { state.loop.read(m.s.tokenizer->decoded_token(token).bytes); }
        }
        const bool thinking = !m.raw && in_reasoning;
        if (thinking) {
            ++state.reasoning_tokens;
            ++state.model_thinking_tokens;
            if (budget && !state.applied && !state.spent && state.model_thinking_tokens > *budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
        }
        if (m.stop_token(token)) {
            if (m.s.policy.publish_stop_token) { m.feed_token(state, token, m.preview_output, count, nullptr); }
            const bool stopped = m.terminalize(state, m.preview_output, true);
            return complete(count, stopped ? FinishReason::StopString : FinishReason::StopToken);
        }
        const bool in_call = !m.raw && (state.parser.phase() == Phase::Name || state.parser.phase() == Phase::Args);
        StopMatch match;
        m.feed_token(state, token, m.preview_output, count, &match);
        if (in_reasoning && state.parser.phase() != Phase::Reasoning) { state.loop.close(state.canonical_reasoning_tokens); }
        if (thinking && budget && state.parser.phase() != Phase::Reasoning && state.model_thinking_tokens >= *budget) {
            state.spent = true;
        }
        if (match.found) {
            m.stop_at(state, match, m.preview_output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }
        if (in_call) {
            state.call_loop.read(m.s.tokenizer->decoded_token(token).bytes);
        } else if (m.s.json_answer && (state.parser.phase() == Phase::Content || state.parser.phase() == Phase::Text)) {
            state.answer_loop.read(m.s.tokenizer->decoded_token(token).bytes);
        }
        if (state.call_loop.detected() || state.answer_loop.detected()) {
            m.terminalize(state, m.preview_output, false, false);
            return complete(count, FinishReason::OutputLimit);
        }
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        const bool stopped = m.terminalize(state, m.preview_output, false);
        return complete(count, stopped ? FinishReason::StopString : limit_reason);
    }
    if (budget && !state.applied && !state.spent && state.parser.phase() == Phase::Reasoning &&
        state.model_thinking_tokens == *budget) {
        // The control and one model token after it must fit the output budget; otherwise the turn ends at its limit.
        const std::uint64_t remaining = total_budget_remaining - count;
        if (remaining < m.s.thinking_control->size() + 1U) {
            m.terminalize(state, m.preview_output, false, false);
            return complete(count, limit_reason);
        }
        state.control_pending = true;
        return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
    }
    if (m.loops(state)) {
        // Conclude injects the budget's control when it and one model token still fit; otherwise the turn ends here.
        if (m.s.thinking.loop == ReasoningLoopAction::Conclude &&
            total_budget_remaining - count >= m.s.thinking_control->size() + 1U) {
            state.control_pending = true;
            return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
        }
        m.terminalize(state, m.preview_output, false, false);
        return complete(count, FinishReason::OutputLimit);
    }
    return complete(count, FinishReason::None);
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr) { return total_budget_remaining; }
    const State& state = impl_->committed;
    if (state.control_pending) { return 0; }
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    const bool budgeted = budget && !state.applied && !state.spent && !impl_->raw;
    const bool guarded  = impl_->guards(state);
    if (!budgeted && !guarded) { return total_budget_remaining; }
    std::uint32_t left = std::numeric_limits<std::uint32_t>::max();
    if (budgeted) { left = *budget - std::min(*budget, state.model_thinking_tokens); }
    // The loop guard reads the reasoning at the end of a round: one that crossed its next check would move it with the
    // drafts, and speculation may not change a request's output (--reproducible).
    if (guarded) { left = std::min(left, tokens_to_loop_check(state.loop.next_check, state.canonical_reasoning_tokens)); }
    // A round may open the reasoning ([THINK], not a thinking token) and then fill what is left.
    const std::uint64_t cap = state.parser.phase() == Phase::Reasoning ? left : std::uint64_t{left} + 1U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(total_budget_remaining, cap));
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->committed.control_pending) { return {}; }
    return *impl_->s.thinking_control;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || !std::equal(tokens.begin(), tokens.end(), expected.begin(), expected.end())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    m.begin_preview();
    State& state = m.preview;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (state.parser.phase() == Phase::Reasoning) {
            ++state.reasoning_tokens;
            ++state.canonical_reasoning_tokens;
        }
        m.feed_token(state, tokens[index], m.preview_output, static_cast<std::uint32_t>(index + 1), nullptr);
    }
    if (state.parser.phase() == Phase::Reasoning) {
        throw std::logic_error("the thinking control did not close the reasoning");
    }
    m.grammar.accept(tokens);
    state.control_pending   = false;
    state.applied           = true;
    state.injected_tokens   = static_cast<std::uint32_t>(tokens.size());
    m.preview_finish_reason = FinishReason::None;
    m.preview_ready         = true;
    return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    if (!budget || impl_->raw || effective_output_tokens <= *budget) { return; }
    const std::uint64_t required =
        static_cast<std::uint64_t>(*budget) + thinking_close_tokens(impl_->s.thinking_control->size());
    if (effective_output_tokens < required) {
        throw std::invalid_argument("effective output capacity after the thinking budget must fit the complete "
                                    "control suffix and one post-close model token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString || reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    m.begin_preview();
    m.preview.control_pending = false;
    m.terminalize(m.preview, m.preview_output, false, false, reason == FinishReason::Cancelled);
    m.preview_finish_reason = reason;
    m.preview_ready         = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr || !impl_->preview_ready) {
        throw std::logic_error("Mistral 5 output session: commit_preview without a preview to commit");
    }
    Impl& m = *impl_;
    std::swap(m.committed, m.preview);
    m.loop_history.commit(m.committed.loop, m.guards(m.committed) && m.committed.parser.phase() == Phase::Reasoning);
    m.preview_ready        = false;
    PublishedOutput output = std::move(m.preview_output);
    m.preview_output.clear();
    m.grammar.confirm();
    if (m.committed.terminal) { m.tool_calls = m.committed.parser.take_calls(); }
    return output;
}

void OutputSession::discard_preview() {
    if (impl_ == nullptr) { return; }
    impl_->grammar.discard();
    impl_->preview_ready = false;
    impl_->preview_output.clear();
}

runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (impl_ == nullptr || impl_->committed.terminal) { return {}; }
    const State& state     = impl_->committed;
    const bool concluded   = state.loop.detected && state.applied; // raw output too: the guard closed it
    if (impl_->raw && !concluded) { return {}; }
    const bool reasoning   = state.parser.phase() == Phase::Reasoning;
    const OutputMarkers& k = impl_->s.markers;
    // A used-up budget holds for the whole turn: [THINK] may not open another, uncapped, reasoning block; nor may it
    // after an opened answer, whose empty block ended the reasoning.
    if ((concluded || (impl_->s.thinking.budget && (state.applied || state.spent)) || impl_->s.answer_opened) &&
        !reasoning) {
        return {.close = k.think, .ends = {k.think, -1}, .withheld = -1};
    }
    if (impl_->s.thinking.end_turn_in_thinking || !reasoning) { return {}; }
    return {.close = k.think_end, .ends = {k.eos, -1}, .withheld = -1};
}

bool OutputSession::constrained() const noexcept { return impl_ != nullptr && impl_->grammar; }

void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (impl_ != nullptr) { impl_->grammar.observe(timings, prepare_seconds); }
}

void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (impl_ != nullptr) { impl_->grammar.uploaded(bytes); }
}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) { return std::nullopt; }
    ConstraintObservation result = impl_->grammar.observation();
    const State& state           = impl_->committed;
    result.branch                = state.opened_call || !impl_->tool_calls.empty() ? ConstraintOutputBranch::Tools
                                   : state.opened_content                          ? ConstraintOutputBranch::Content
                                                                                   : ConstraintOutputBranch::Undecided;
    return result;
}

runtime::MaskFill OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                               std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    return impl_->grammar.masks(drafts, words, held, parents);
}

bool OutputSession::constraint_pending() const noexcept { return impl_ != nullptr && impl_->grammar.pending(); }
bool OutputSession::constraint_slow() const noexcept { return impl_ != nullptr && impl_->grammar.slow(); }

std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return impl_ != nullptr ? impl_->grammar.failure() : std::exception_ptr{};
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

bool OutputSession::has_tool_calls() const noexcept { return impl_ != nullptr && !impl_->tool_calls.empty(); }

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    if (impl_ == nullptr) { return {}; }
    ToolCallParseDiagnostics out = impl_->committed.parser.diagnostics();
    out.repeated_call_text       = impl_->committed.call_loop.detected();
    out.repeated_answer_text     = impl_->committed.answer_loop.detected();
    return out;
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->committed.reasoning_tokens : 0;
}

std::uint32_t OutputSession::canonical_reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->committed.canonical_reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{.configured_budget     = impl_->s.thinking.budget,
                               .model_thinking_tokens = impl_->committed.model_thinking_tokens,
                               .injected_tokens       = impl_->committed.injected_tokens,
                               .applied               = impl_->committed.applied,
                               .loop_detected         = impl_->committed.loop.detected,
                               .loop_thinking_tokens  = impl_->committed.loop.tokens,
                               .loop_coverage         = impl_->committed.loop.coverage,
                               .loop_run_on_chars     = impl_->committed.loop.run_on_chars};
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->committed.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->committed.matched_stop_order;
    if (index >= impl_->s.policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->s.policy.strings[index].text;
}

} // namespace infernix::models::mistral5
