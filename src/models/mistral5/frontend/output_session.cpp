#include "models/mistral5/frontend/output_session.h"

#include "models/output_text.h"
#include "models/reasoning_loop.h"
#include "runtime/contract/execution.h"
#include "text/grammar.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Phase = ReplyParser::Phase;

std::size_t channel_index(OutputChannel channel) noexcept { return channel == OutputChannel::Reasoning ? 0 : 1; }

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

// The earliest match wins: by token, then by byte, then by declaration (as the other families' sessions order them).
bool precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut, std::uint32_t order, const StopMatch& current) {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) { return committed_tokens < current.committed_tokens; }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return order < current.declaration_order;
}

// Everything one round's preview copies.
struct State {
    explicit State(std::shared_ptr<const ReplyRules> rules) : parser(std::move(rules)) {}
    ReplyParser parser;
    std::array<std::string, 2> stop_pending; // per channel: bytes that may start a stop string
    std::uint64_t decoded_bytes = 0;         // bytes fed to the channels (stop-match order)
    std::string raw_utf8;                    // raw output's incomplete code point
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
    // The reasoning-loop guard: the words of the round being previewed (the committed ones are Impl::loop_words),
    // the reasoning's recent characters, and what fired.
    std::string loop_partial;
    std::string loop_tail;
    std::vector<LoopWord> loop_round;
    std::uint32_t loop_next_check      = kLoopCheckTokens;
    bool loop_detected                 = false;
    std::uint32_t loop_thinking_tokens = 0;
    float loop_coverage                = 0.0F;
    std::uint32_t loop_run_on_chars    = 0;
};

void feed_channel(State& state, OutputChannel channel, std::string_view text, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best) {
    if (text.empty()) { return; }
    std::string& pending          = state.stop_pending[channel_index(channel)];
    std::string combined          = pending;
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;
    if (best != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel || stop.text.empty()) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const auto order = static_cast<std::uint32_t>(declaration);
            if (!precedes(committed_tokens, combined_start + found, order, *best)) { continue; }
            PublishedOutput candidate = emitted;
            candidate.append(channel, std::string_view(combined).substr(0, found));
            if (stop.include_in_output) { candidate.append(channel, stop.text); }
            *best = StopMatch{.found             = true,
                              .committed_tokens  = committed_tokens,
                              .byte_cut          = combined_start + found,
                              .declaration_order = order,
                              .output            = std::move(candidate)};
        }
    }
    const std::size_t hold = stop_hold_size(combined, channel, policy);
    emitted.append(channel, std::string_view(combined).substr(0, combined.size() - hold));
    pending = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
}

// Publishes what a channel held for a stop string's possible start.
void flush_channel(State& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    emitted.append(channel, pending);
    pending.clear();
}

} // namespace

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!values_.empty() && values_.back().channel == channel) {
        values_.back().text.append(text);
    } else {
        values_.push_back(OutputDelta{.channel = channel, .text = std::string(text)});
    }
}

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
            feed_channel(state, OutputChannel::Content, consume_generated_utf8(state.raw_utf8), s.policy, emitted,
                         committed_tokens, best);
            return;
        }
        const Phase after = state.parser.phase();
        // A call's text (a call that is not one) is the tool's data: no stop string matches it.
        static const StopPolicy kNoStops{};
        const bool call_text = before == Phase::Name || before == Phase::Args;
        for (const OutputDelta& delta : out.deltas) {
            if (delta.channel == OutputChannel::Content) { state.opened_content = true; }
            feed_channel(state, delta.channel, delta.text, call_text ? kNoStops : s.policy, emitted, committed_tokens,
                         call_text ? nullptr : best);
        }
        if (before == Phase::Reasoning && after != Phase::Reasoning) {
            flush_channel(state, OutputChannel::Reasoning, emitted);
        }
        if ((before == Phase::Content || before == Phase::Text) && (after == Phase::Reasoning || after == Phase::Name)) {
            flush_channel(state, OutputChannel::Content, emitted); // reasoning or a call ends the adjacent text
        }
        if (after == Phase::Name && before != Phase::Name) { state.opened_call = true; }
    }

    // The turn ends: `turn_ended` (its end token) closes an open call; a limit or a cancellation makes it text. The parser
    // held the text's last white space until here: with `stops` a stop string in it still ends the text there (true).
    bool terminalize(State& state, PublishedOutput& emitted, bool turn_ended, bool stops = true) const {
        ReplyText out;
        const Phase before = state.parser.phase();
        stops              = stops && before != Phase::Name && before != Phase::Args; // a call's text matches none
        StopMatch match;
        state.parser.finish(out, turn_ended);
        if (raw) {
            if (!state.raw_utf8.empty()) {
                state.raw_utf8.clear();
                feed_channel(state, OutputChannel::Content, kUtf8Replacement, s.policy, emitted, 0, nullptr);
            }
        } else {
            for (const OutputDelta& delta : out.deltas) {
                feed_channel(state, delta.channel, delta.text, s.policy, emitted, 0, stops ? &match : nullptr);
            }
        }
        state.terminal = true;
        if (match.found) {
            stop_at(state, match, emitted);
            return true;
        }
        flush_channel(state, OutputChannel::Reasoning, emitted);
        flush_channel(state, OutputChannel::Content, emitted);
        return false;
    }

    // The text ends at a stop string: calls closed before it stay, an open one is cut.
    static void stop_at(State& state, StopMatch& match, PublishedOutput& emitted) {
        state.matched_stop_order = match.declaration_order;
        state.stop_pending       = {};
        state.terminal           = true;
        emitted                  = std::move(match.output);
    }

    void begin_preview() {
        preview       = committed;
        preview_ready = false;
        preview_output.clear();
    }

    [[nodiscard]] bool guards(const State& state) const noexcept {
        return s.thinking.loop != ReasoningLoopAction::Off && !state.loop_detected && !state.applied;
    }

    // Whether the open reasoning loops: read once per kLoopCheckTokens reasoning tokens, at the end of a round.
    // Raw output is guarded too, so the count is the parser's and not the published one.
    [[nodiscard]] bool loops(State& state) const {
        if (!guards(state) || state.parser.phase() != Phase::Reasoning ||
            state.canonical_reasoning_tokens < state.loop_next_check) {
            return false;
        }
        state.loop_next_check = (state.canonical_reasoning_tokens / kLoopCheckTokens + 1) * kLoopCheckTokens;
        double coverage       = 1.0;
        if (!periodic_tail(state.loop_tail)) {
            const std::size_t keep =
                std::min(loop_words.size(), kLoopHistoryWords - std::min(kLoopHistoryWords, state.loop_round.size()));
            std::vector<LoopWord> words(loop_words.end() - static_cast<std::ptrdiff_t>(keep), loop_words.end());
            words.insert(words.end(), state.loop_round.begin(), state.loop_round.end());
            coverage = loop_passage_coverage(words);
        }
        const std::size_t run_on = coverage >= kLoopCoverage ? 0 : longest_hyphen_chain(state.loop_tail);
        if (coverage < kLoopCoverage && run_on < kLoopRunOnChars) { return false; }
        state.loop_detected        = true;
        state.loop_thinking_tokens = state.canonical_reasoning_tokens;
        state.loop_coverage        = static_cast<float>(coverage);
        state.loop_run_on_chars    = run_on >= kLoopRunOnChars ? static_cast<std::uint32_t>(run_on) : 0U;
        return true;
    }

    // Keeps the committed round's words (bounded). A closed reasoning or a guard that is done drops them.
    void commit_loop_words() {
        if (!guards(committed) || committed.parser.phase() != Phase::Reasoning) {
            loop_words.clear();
            committed.loop_partial.clear();
            committed.loop_tail.clear();
        } else {
            loop_words.insert(loop_words.end(), committed.loop_round.begin(), committed.loop_round.end());
            if (loop_words.size() > 2 * kLoopHistoryWords) {
                loop_words.erase(loop_words.begin(),
                                 loop_words.end() - static_cast<std::ptrdiff_t>(kLoopHistoryWords));
            }
        }
        committed.loop_round.clear();
    }

    void accept_grammar(std::span<const TokenId> tokens) const {
        if (!s.grammar) { return; }
        try {
            s.grammar->accept(tokens);
        } catch (const std::exception& error) {
            s.grammar->discard();
            throw runtime::RequestOutputError(std::string("constrained output: ") + error.what());
        }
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
    std::vector<LoopWord> loop_words;          // the open reasoning's committed words (the loop guard)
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
        m.accept_grammar(tokens.first(count));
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
            if (m.guards(state)) {
                const std::string_view bytes = m.s.tokenizer->decoded_token(token).bytes;
                append_words(bytes, state.loop_partial, state.loop_round);
                append_tail(bytes, state.loop_tail);
            }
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
        StopMatch match;
        m.feed_token(state, token, m.preview_output, count, &match);
        if (thinking && budget && state.parser.phase() != Phase::Reasoning && state.model_thinking_tokens >= *budget) {
            state.spent = true;
        }
        if (match.found) {
            m.stop_at(state, match, m.preview_output);
            return complete(match.committed_tokens, FinishReason::StopString);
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
    if (guarded) { left = std::min(left, tokens_to_loop_check(state.loop_next_check, state.canonical_reasoning_tokens)); }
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
    m.accept_grammar(tokens);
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
    m.terminalize(m.preview, m.preview_output, false, false);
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
    m.commit_loop_words();
    m.preview_ready        = false;
    PublishedOutput output = std::move(m.preview_output);
    m.preview_output.clear();
    if (m.s.grammar) { m.s.grammar->confirm(); }
    if (m.committed.terminal) { m.tool_calls = m.committed.parser.take_calls(); }
    return output;
}

void OutputSession::discard_preview() {
    if (impl_ == nullptr) { return; }
    if (impl_->s.grammar) { impl_->s.grammar->discard(); }
    impl_->preview_ready = false;
    impl_->preview_output.clear();
}

runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (impl_ == nullptr || impl_->committed.terminal) { return {}; }
    const State& state     = impl_->committed;
    const bool concluded   = state.loop_detected && state.applied; // raw output too: the guard closed it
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

bool OutputSession::constrained() const noexcept { return impl_ != nullptr && impl_->s.grammar != nullptr; }

void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (constrained()) { impl_->s.grammar->observe(timings, prepare_seconds); }
}

void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (constrained()) { impl_->s.grammar->uploaded(bytes); }
}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) { return std::nullopt; }
    ConstraintObservation result = impl_->s.grammar->observation();
    const State& state           = impl_->committed;
    result.branch                = state.opened_call || !impl_->tool_calls.empty() ? ConstraintOutputBranch::Tools
                                   : state.opened_content                          ? ConstraintOutputBranch::Content
                                                                                   : ConstraintOutputBranch::Undecided;
    return result;
}

runtime::MaskFill OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                               std::span<const std::uint32_t*> held) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    const text::GrammarSession::Masks masks = impl_->s.grammar->masks(drafts, words, held);
    return {.dead = masks.dead, .written = masks.written};
}

bool OutputSession::constraint_pending() const noexcept { return constrained() && impl_->s.grammar->pending(); }

std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return constrained() ? impl_->s.grammar->failure() : std::exception_ptr{};
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

bool OutputSession::has_tool_calls() const noexcept { return impl_ != nullptr && !impl_->tool_calls.empty(); }

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->committed.parser.diagnostics() : ToolCallParseDiagnostics{};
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
                               .loop_detected         = impl_->committed.loop_detected,
                               .loop_thinking_tokens  = impl_->committed.loop_thinking_tokens,
                               .loop_coverage         = impl_->committed.loop_coverage,
                               .loop_run_on_chars     = impl_->committed.loop_run_on_chars};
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
