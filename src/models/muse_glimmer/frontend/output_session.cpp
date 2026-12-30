#include "models/muse_glimmer/frontend/output_session.h"

#include "models/call_loop.h"
#include "models/output_text.h"
#include "models/reasoning_loop.h"
#include "models/turn_grammar.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

enum class Phase { Between, Header, User, Commentary, Reasoning, Tool };

OutputChannel channel(Phase phase) {
    return phase == Phase::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content;
}

// Text that grows with the turn and is copied with its state for every preview: the copies share the bytes, each with its own length. Only
// the state that was copied last goes on, so what a discarded preview wrote behind a state's length is dropped by its next append.
class GrowingText {
public:
    void append(std::string_view more) {
        if (!bytes_) { bytes_ = std::make_shared<std::string>(); }
        bytes_->resize(size_);
        bytes_->append(more);
        size_ = bytes_->size();
    }
    void clear() { // the bytes may be another state's
        bytes_.reset();
        size_ = 0;
    }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    operator std::string_view() const noexcept { return bytes_ ? std::string_view(*bytes_).substr(0, size_) : std::string_view(); }
    [[nodiscard]] std::string take() {
        std::string out(static_cast<std::string_view>(*this));
        clear();
        return out;
    }

private:
    std::shared_ptr<std::string> bytes_;
    std::size_t size_ = 0;
};

struct State {
    Phase phase = Phase::Header;
    // A rendered generation suffix already supplies <|start|>assistant.
    std::string header = "assistant";
    std::string recipient;
    GrowingText tool_body;
    std::optional<CallStream> call; // a constrained turn's open call
    bool call_named     = false;    // it went out: tool_body is what was published of its arguments (its text before that)
    bool call_cut_short = false;    // it ended before its arguments did: the grammar refuses the token that did it, read here first
    std::string utf8;
    StopChannels channels;
    std::optional<std::string> matched_stop;
    std::uint32_t reasoning = 0; // tokens of the reasoning messages, an injected budget message's too
    std::uint32_t thought   = 0; // those the model wrote: what the budget and the loop guard count
    ToolCallParseDiagnostics diagnostics;
    std::string unclosed; // Impl::gathers_calls: the open reasoning from its first calls wrapper on, or the end of it that may begin one
    bool unclosed_too_long = false; // it is not held: what ends that reasoning cannot be known
    bool answered = false; // the turn published text
    bool finished = false;
    bool control_pending = false;  // the thinking budget is used up, or the loop guard fired, and the model still reasons
    std::uint32_t controls = 0;    // applied
    std::uint32_t injected = 0;    // tokens of those
    LoopGuard loop; // over every reasoning message of the turn
    CallLoopGuard call_loop; // over every message to a tool
    JsonAnswerLoopGuard answer_loop; // over a JSON answer's strings
    bool wrote_content = false;    // a commentary or answer message has text: the next one starts a paragraph
    bool initial_opener() const noexcept { return phase == Phase::Header && header == "assistant"; }
};

struct Preview {
    State next;
    PublishedOutput output;
    std::vector<GeneratedToolCall> calls;
};

bool feed(Preview& preview, std::string_view bytes, const StopPolicy& policy) {
    auto& s = preview.next;
    s.utf8.append(bytes);
    StopMatch match;
    s.channels.feed(channel(s.phase), consume_generated_utf8(s.utf8), policy, preview.output, 0, &match);
    if (!match.found) { return false; }
    preview.output = std::move(match.output);
    s.matched_stop = policy.strings[match.declaration_order].text;
    s.channels.drop();
    return true;
}

bool flush(Preview& p, const StopPolicy& stop) {
    auto& s = p.next;
    if (!s.utf8.empty()) {
        s.utf8.clear();
        if (feed(p, kUtf8Replacement, stop)) { return true; }
    }
    s.channels.flush(channel(s.phase), p.output);
    return false;
}

} // namespace

struct OutputSession::Impl {
    Settings settings;
    State state;
    std::optional<Preview> pending;
    std::vector<GeneratedToolCall> calls;
    LoopHistory loop_history;
    TurnGrammar grammar{settings.grammar};

    explicit Impl(Settings s) : settings(std::move(s)) {
        if (!settings.tokenizer) { throw std::invalid_argument("Muse Glimmer output has no tokenizer"); }
        // Raw output is one content channel without reasoning accounting: refused rather than ignored.
        if (settings.output.raw && settings.thinking.budget) {
            throw std::invalid_argument("Muse Glimmer 1.5: a thinking budget needs split output; raw output does not count thinking");
        }
        if (settings.output.raw && settings.thinking.loop != ReasoningLoopAction::Off) {
            throw std::invalid_argument("Muse Glimmer 1.5: the reasoning loop guard needs split output; raw output does not follow thinking");
        }
        if (plain() || settings.answer_opened) { state.phase = Phase::User; state.header.clear(); }
    }

    bool plain() const noexcept { return settings.output.raw || settings.raw_prompt; }

    // Opens the message the header names; one it garbled is the answer's.
    void finish_header(Preview& p) const {
        auto& s = p.next;
        constexpr std::string_view lead = "assistant to=";
        auto name = std::string_view(s.header);
        name.remove_prefix(name.starts_with(lead) ? lead.size() : name.size());
        s.unclosed.clear();
        s.unclosed_too_long = false;
        if (name == "self") { s.phase = Phase::Reasoning; }
        else if (name == "commentary") { s.phase = Phase::Commentary; }
        else if (name.empty() || name == "user") { s.phase = Phase::User; }
        else if (!settings.declarations || (!settings.declarations->allow_undeclared && !tolerant() &&
                    !settings.declarations->schemas.contains(std::string(name)))) {
            s.phase = Phase::User; // a call nothing can answer is text
            s.diagnostics.marker_seen = true;
            s.diagnostics.fallback_reason = ToolCallParseFallbackReason::UndeclaredTool;
        } else {
            s.phase = Phase::Tool;
            s.recipient = name;
            s.diagnostics.marker_seen = true;
        }
        if ((s.phase == Phase::Commentary || s.phase == Phase::User) && std::exchange(s.wrote_content, false)) {
            p.output.append(OutputChannel::Content, "\n\n");
        }
        s.header.clear();
    }

    // --tolerant-tool-calls. A constrained turn is well formed as it is.
    bool tolerant() const noexcept { return settings.output.tolerant_tool_calls && !settings.grammar; }
    // Whether a reasoning the model ends the turn in may hold its calls (a turn may end there: --end-in-thinking allow).
    bool gathers_calls() const noexcept { return tolerant() && settings.thinking.end_turn_in_thinking && settings.declarations != nullptr; }
    void gather(State& s, std::string_view bytes) const {
        constexpr std::size_t kMost = std::size_t{1} << 20;
        if (s.unclosed_too_long) { return; }
        const bool open = s.unclosed.starts_with(kCallsOpener);
        s.unclosed.append(bytes);
        if (s.unclosed.size() > kMost) {
            s.unclosed          = {};
            s.unclosed_too_long = true;
            return;
        }
        if (open) { return; }
        const std::size_t at = s.unclosed.find(kCallsOpener);
        s.unclosed.erase(0, at != s.unclosed.npos ? at : s.unclosed.size() - std::min(s.unclosed.size(), kCallsOpener.size() - 1));
    }

    void publish_calls(Preview& p, std::vector<GeneratedToolCall>&& calls, bool recovered) const {
        auto& d = p.next.diagnostics;
        d.structured_call_count += static_cast<std::uint32_t>(calls.size());
        d.tolerant_recovered = d.tolerant_recovered || recovered;
        for (GeneratedToolCall& call : calls) {
            const auto needs = settings.declarations->required.find(call.name);
            if (needs != settings.declarations->required.end() && omits_required(call.arguments_json, needs->second)) {
                ++d.required_arguments_missing; // published as it is
            }
            p.calls.push_back(std::move(call));
        }
    }

    // Whether the client can send a call of this name back.
    bool callable(const std::string& name) const {
        return settings.declarations->schemas.contains(name) || returnable_tool_name(name, settings.output.tool_name_max_length);
    }

    // Reads the message to a tool that ends here; `cut`: at the output's limit. False: it was published as text.
    bool read_calls(Preview& p, bool cut) const {
        auto& s           = p.next;
        ToolCallRead read = tolerant() ? recover_tool_calls(s.recipient, s.tool_body, *settings.declarations, cut)
                                       : read_tool_call(s.recipient, s.tool_body, *settings.declarations);
        if (!std::ranges::all_of(read.calls, [&](const GeneratedToolCall& call) { return callable(call.name); })) {
            read = {.reason = ToolCallParseFallbackReason::InvalidToolName};
        }
        if (read.calls.empty()) {
            publish_call_text(p, read.reason);
            return false;
        }
        if (read.reason != ToolCallParseFallbackReason::None) { s.diagnostics.fallback_reason = read.reason; }
        publish_calls(p, std::move(read.calls), read.recovered);
        s.tool_body.clear();
        s.recipient.clear();
        return true;
    }

    // The constrained route's call (Settings::grammar): published as it is written once its invocation has named the recipient,
    // so it can no longer become text. One that a limit or a cancellation cuts inside its arguments is neither a call nor text.
    void publish_step(Preview& p, std::string name, std::string arguments, bool complete) const {
        p.output.append(ToolCallDelta{.index     = static_cast<std::uint32_t>(calls.size() + p.calls.size()),
                                      .name      = std::move(name),
                                      .arguments = std::move(arguments),
                                      .complete  = complete});
    }
    void open_constrained_call(Preview& p) const {
        p.next.call.emplace(p.next.recipient, *settings.declarations);
        p.next.call_named = false;
    }
    void feed_constrained_call(Preview& p, std::string_view bytes) const {
        auto& s           = p.next;
        std::string piece = s.call->feed(bytes);
        if (!s.call_named) {
            s.tool_body.append(bytes);
            const auto& name = s.call->invocation();
            if (!name) { return; }
            if (*name != s.recipient || !callable(*name)) {
                s.call.reset(); // text, as read_calls finds when it ends
                return;
            }
            s.call_named = true;
            s.tool_body.clear();
            publish_step(p, s.recipient, {}, false);
        }
        if (piece.empty()) { return; }
        p.next.tool_body.append(piece); // its arguments so far
        publish_step(p, {}, std::move(piece), false);
    }
    void close_constrained_call(Preview& p) const {
        auto& s          = p.next;
        std::string rest = s.call->end();
        if (!s.call->complete()) {
            s.call_cut_short = true;
            s.recipient.clear();
            s.tool_body.clear();
            s.call.reset();
            return;
        }
        s.tool_body.append(rest);
        publish_step(p, {}, std::move(rest), true);
        std::vector<GeneratedToolCall> one;
        one.push_back({.name = std::exchange(s.recipient, {}), .arguments_json = s.tool_body.take()});
        publish_calls(p, std::move(one), false);
        s.call.reset();
    }

    // A call that cannot be read, or that the output's limit cut, is published as text.
    void publish_call_text(Preview& p, ToolCallParseFallbackReason reason = ToolCallParseFallbackReason::MalformedStructure) const {
        auto& s = p.next;
        s.answered                    = true;
        s.diagnostics.fallback_reason = reason;
        s.phase = Phase::User;
        (void)feed(p, s.tool_body.take(), {});
        s.recipient.clear();
    }

    bool close(Preview& p) const {
        auto& s = p.next;
        if (s.phase == Phase::Header || s.phase == Phase::Between) { // a message that ended before its body
            s.header.clear();
            s.phase = Phase::Between;
            return false;
        }
        if (s.phase == Phase::Tool && s.call) {
            close_constrained_call(p);
        } else if (s.phase == Phase::Tool) {
            if (!read_calls(p, false)) { (void)flush(p, {}); }
        } else if (flush(p, settings.stop)) {
            return true;
        }
        s.phase = Phase::Between;
        return false;
    }

    // `injected`: a control's token, not the model's.
    FinishReason token(Preview& p, TokenId id, bool injected = false) const {
        auto& s = p.next;
        // An end token ends the message it stands in, and the reply where the stop policy holds it (the frontend adds both
        // unless the request ignores them, StopPolicy::include_model_defaults).
        const bool terminal = id == kEos || id == kEndTurn;
        const bool stop = std::find(settings.stop.token_ids.begin(), settings.stop.token_ids.end(), id) != settings.stop.token_ids.end();
        const auto bytes = settings.tokenizer->decode_token_bytes(
            id, plain() && !settings.output.preserve_special_tokens &&
                    !(stop && settings.stop.publish_stop_token));
        if (plain()) {
            if ((!stop || settings.stop.publish_stop_token) && feed(p, bytes, settings.stop)) {
                return FinishReason::StopString;
            }
            if (!stop) { return FinishReason::None; }
            return flush(p, settings.stop) ? FinishReason::StopString : FinishReason::StopToken;
        }
        if (terminal || id == kEndMessage) {
            // Natural stop before any model-written opener or after a closed EOM does not
            // publish the engine's seeded prompt header as generated text.
            if (terminal && stop && s.initial_opener()) { return FinishReason::StopToken; }
            if (stop && s.phase == Phase::Reasoning && gathers_calls() && !s.answered && s.diagnostics.structured_call_count == 0) {
                auto calls = calls_at_end(s.unclosed, *settings.declarations); // the thinking keeps their text
                if (!calls.empty()) { publish_calls(p, std::move(calls), true); }
            }
            if (s.phase != Phase::Between && close(p)) { return FinishReason::StopString; }
            return stop ? FinishReason::StopToken : FinishReason::None;
        }
        if (stop) {
            if (s.phase == Phase::Tool) { publish_call_text(p); }
            return flush(p, settings.stop) ? FinishReason::StopString : FinishReason::StopToken;
        }
        if (id == kMessageStart) {
            if (close(p)) { return FinishReason::StopString; } // a body the model did not end
            s.phase = Phase::Header;
            s.header.clear();
            return FinishReason::None;
        }
        if (id == kMessageBody && s.phase == Phase::Header) {
            finish_header(p);
            if (settings.grammar && s.phase == Phase::Tool) { open_constrained_call(p); }
            return FinishReason::None;
        }
        if (settings.tokenizer->is_special_token(id)) { return FinishReason::None; } // no body's text
        if (s.phase == Phase::Between) { s.phase = Phase::User; } // text with no header of its own
        if (s.phase == Phase::Header) {
            s.header.append(bytes);
            if (s.header.size() <= 512) { return FinishReason::None; }
            s.phase = Phase::User; // no header is this long
            return feed(p, std::exchange(s.header, {}), settings.stop) ? FinishReason::StopString : FinishReason::None;
        }
        if (s.phase == Phase::Tool) { s.call_loop.read(bytes); }
        if (s.phase == Phase::Tool && s.call) {
            feed_constrained_call(p, bytes);
            return FinishReason::None;
        }
        if (s.phase == Phase::Tool) {
            s.tool_body.append(bytes);
            if (s.tool_body.size() > (1U << 20)) { publish_call_text(p); }
            return FinishReason::None;
        }
        // Commentary is the model's visible text before its calls: the template renders a calling turn's content back as
        // commentary, so a client that returns the content returns the same tokens. (Meta's response template drops it.)
        if (s.phase == Phase::Reasoning) {
            ++s.reasoning;
            s.thought += injected ? 0 : 1;
            if (guarded(s) && !injected) { s.loop.read(bytes); }
            if (gathers_calls()) { gather(s, bytes); }
        }
        else {
            s.wrote_content = s.answered = true;
            if (settings.json_answer && s.phase == Phase::User) { s.answer_loop.read(bytes); }
        }
        return feed(p, bytes, settings.stop) ? FinishReason::StopString : FinishReason::None;
    }

    void end(Preview& p, FinishReason reason) const {
        if (p.next.call) { // cut
            if (p.next.call->complete()) { close_constrained_call(p); } // behind its arguments
            p.next.call.reset();
            p.next.tool_body.clear();
            p.next.recipient.clear();
            p.next.phase = Phase::Between;
        }
        // A limit inside a message's header publishes nothing of it.
        if (reason != FinishReason::Cancelled && p.next.phase != Phase::Between && p.next.phase != Phase::Header) {
            const bool cut = reason == FinishReason::OutputLimit || reason == FinishReason::ContextCapacity;
            if (p.next.phase == Phase::Tool) {
                if (!cut || !tolerant()) {
                    publish_call_text(p);
                } else if (read_calls(p, true)) {
                    p.next.phase = Phase::Between;
                }
            }
            (void)flush(p, settings.stop);
        }
        p.next.control_pending = false;
        p.next.finished = true;
    }

    bool guarded(const State& s) const noexcept {
        return !plain() && settings.thinking.loop != ReasoningLoopAction::Off && !s.loop.detected;
    }
    // Whether the open reasoning must end: it loops, or it reasons again after the guard concluded it.
    bool looping(Preview& p) const {
        State& s = p.next;
        return s.loop.detected || (guarded(s) && loop_history.loops(s.loop, s.thought));
    }
    std::optional<std::uint32_t> thinking_budget() const noexcept {
        return plain() ? std::nullopt : settings.thinking.budget;
    }
    const std::vector<TokenId>& control(const State& s) const noexcept {
        return s.controls == 0 || settings.grammar ? *settings.thinking_close : *settings.thinking_answer;
    }
};

OutputSession::OutputSession() noexcept = default;
OutputSession::OutputSession(Settings settings) : impl_(std::make_unique<Impl>(std::move(settings))) {}
OutputSession::~OutputSession() = default;
OutputSession::OutputSession(OutputSession&&) noexcept = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens, std::uint32_t remaining,
                                                     FinishReason limit_reason) {
    auto& i = *impl_;
    if (i.pending || i.state.finished || i.state.control_pending) {
        throw std::logic_error("Muse Glimmer output preview out of order");
    }
    Preview p{.next = i.state};
    runtime::OutputDecision decision;
    const auto count = std::min<std::size_t>(tokens.size(), remaining);
    for (const auto id : tokens.first(count)) {
        ++decision.accepted_tokens;
        const bool reasoning   = p.next.phase == Phase::Reasoning;
        decision.finish_reason = i.token(p, id);
        if (reasoning && p.next.phase != Phase::Reasoning) { p.next.loop.close(p.next.thought); }
        if (!decision.finished() && p.next.answer_loop.detected()) {
            p.next.diagnostics.repeated_answer_text = true;
            decision.finish_reason                  = FinishReason::OutputLimit;
            i.end(p, decision.finish_reason);
        }
        if (!decision.finished() && p.next.call_loop.detected()) {
            // Its call is text, whatever a tolerant read makes of a cut one; what went out of a constrained call stays open (end).
            if (p.next.phase == Phase::Tool && !p.next.call) { i.publish_call_text(p); }
            p.next.diagnostics.repeated_call_text = true;
            decision.finish_reason                = FinishReason::OutputLimit;
            i.end(p, decision.finish_reason);
        }
        if (decision.finished()) { break; }
    }
    if (!decision.finished() && decision.accepted_tokens == remaining) {
        decision.finish_reason = limit_reason;
        i.end(p, limit_reason);
    }
    if (!decision.finished() && p.next.phase == Phase::Reasoning) {
        const auto budget = i.thinking_budget();
        const bool spent  = budget && p.next.thought >= *budget;
        const bool loops  = !spent && i.looping(p);
        // The control and one model token after it must fit the output's budget; otherwise the turn ends at its limit.
        if (!spent && !loops) {
        } else if (remaining - decision.accepted_tokens < i.control(p.next).size() + 1 ||
                   (loops && i.settings.thinking.loop == ReasoningLoopAction::Stop)) {
            decision.finish_reason = loops ? FinishReason::OutputLimit : limit_reason;
            i.end(p, decision.finish_reason);
        } else {
            p.next.control_pending = true;
            decision.continuation  = runtime::ContinuationAction::ApplyTargetControl;
        }
    }
    if (decision.finished()) { p.next.finished = true; }
    i.grammar.accept(tokens.first(decision.accepted_tokens));
    if (p.next.call_cut_short) { throw std::logic_error("Muse Glimmer: the turn's grammar let a call end inside its arguments"); }
    i.pending = std::move(p);
    return decision;
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t remaining) const noexcept {
    if (!impl_) { return remaining; }
    const State& s = impl_->state;
    if (s.control_pending) { return 0; }
    const auto budget = impl_->thinking_budget();
    const bool guard  = impl_->guarded(s) || s.loop.detected; // it still looks at the reasoning, or closes any after it fired
    if (!budget && !guard) { return remaining; }
    // A round is accepted whole and the budget and the loop guard looked at after it, so it may hold no more reasoning than is left
    // to either: both then act at the same token however many drafts a round verifies. A round can also open the reasoning, whose opener holds no
    // reasoning token: between messages it may be written in part, inside another message all of it is still to come.
    const bool inside = s.phase == Phase::User || s.phase == Phase::Tool || s.phase == Phase::Commentary;
    // Once a control has closed the reasoning nothing is left, and an answer or a call would be drafted a few tokens at a time in case
    // the model reasons again. Only the reproducible route pays that: elsewhere such reasoning may run on for the rest of its round.
    if (s.controls != 0 && !impl_->settings.exact_budget) {
        if (inside) { return remaining; }
        // Opening reasoning after the injected assistant prefix needs the
        // recipient and a separate message marker. Even a fresh start needs
        // a start token, a header and the marker. Stop before the first thought.
        if (s.initial_opener()) { return std::min(remaining, impl_->settings.recipient_window); }
    }
    std::uint32_t left = std::numeric_limits<std::uint32_t>::max();
    if (budget) { left = *budget - std::min(*budget, s.thought); }
    if (guard) { left = std::min(left, s.loop.detected ? 0U : tokens_to_loop_check(s.loop.next_check, s.thought)); }
    const std::uint64_t cap = std::uint64_t{left} + (s.phase == Phase::Reasoning ? 0U : inside ? impl_->settings.reasoning_opener_tokens : 1U);
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(remaining, std::max<std::uint64_t>(cap, 1)));
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (!impl_ || !impl_->state.control_pending) { return {}; }
    return impl_->control(impl_->state);
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (!impl_) { throw std::logic_error("output session is empty"); }
    const auto budget = impl_->thinking_budget();
    if (!budget || effective_output_tokens <= *budget) { return; }
    const std::uint64_t required =
        std::uint64_t{*budget} + impl_->settings.thinking_open_tokens + impl_->settings.thinking_close->size() + 1;
    if (effective_output_tokens < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control suffix and one "
            "post-close model token");
    }
}

bool OutputSession::constrained() const noexcept { return impl_ && impl_->grammar; }
runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (!impl_ || impl_->state.finished || impl_->state.phase != Phase::Reasoning || impl_->settings.thinking.end_turn_in_thinking) {
        return {};
    }
    return {.close = kEndMessage, .ends = {kEos, kEndTurn}};
}
void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (impl_) { impl_->grammar.observe(timings, prepare_seconds); }
}
void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (impl_) { impl_->grammar.uploaded(bytes); }
}
std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) { return std::nullopt; }
    ConstraintObservation result = impl_->grammar.observation();
    const State& s               = impl_->state;
    result.branch = s.phase == Phase::Tool || s.diagnostics.structured_call_count != 0 ? ConstraintOutputBranch::Tools
                    : s.phase == Phase::User                                          ? ConstraintOutputBranch::Content
                                                                                      : ConstraintOutputBranch::Undecided;
    return result;
}
runtime::MaskFill OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                               std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    return impl_->grammar.masks(drafts, words, held, parents);
}
bool OutputSession::constraint_pending() const noexcept { return impl_ && impl_->grammar.pending(); }
bool OutputSession::constraint_slow() const noexcept { return impl_ && impl_->grammar.slow(); }
std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return impl_ ? impl_->grammar.failure() : std::exception_ptr{};
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    auto& i = *impl_;
    if (i.pending) { throw std::logic_error("Muse Glimmer terminal preview out of order"); }
    Preview p{.next = i.state};
    if (!p.next.finished && reason != FinishReason::Cancelled) {
        i.end(p, reason);
    } else {
        p.next.finished        = true;
        p.next.control_pending = false;
    }
    i.pending = std::move(p);
    return {.finish_reason = reason};
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens, std::uint32_t remaining) {
    auto& i = *impl_;
    const auto expected = pending_control_tokens();
    if (i.pending || expected.empty() || tokens.size() > remaining || !std::ranges::equal(tokens, expected)) {
        throw std::invalid_argument("Muse Glimmer: not the pending thinking control");
    }
    Preview p{.next = i.state};
    for (const TokenId id : tokens) { (void)i.token(p, id, true); }
    i.grammar.accept(tokens);
    p.next.control_pending = false;
    ++p.next.controls;
    p.next.injected += static_cast<std::uint32_t>(tokens.size());
    i.pending = std::move(p);
    return {.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

PublishedOutput OutputSession::commit_preview() {
    auto& i = *impl_;
    if (!i.pending) { throw std::logic_error("Muse Glimmer has no preview to commit"); }
    auto p = std::move(*i.pending);
    i.pending.reset();
    i.state = std::move(p.next);
    for (auto& call : p.calls) { i.calls.push_back(std::move(call)); }
    i.loop_history.commit(i.state.loop, i.guarded(i.state) && !i.state.finished);
    i.grammar.confirm();
    return std::move(p.output);
}

void OutputSession::discard_preview() {
    if (!impl_) { return; }
    impl_->grammar.discard();
    impl_->pending.reset();
}
std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    if (!impl_) { return {}; }
    return std::exchange(impl_->calls, {});
}
bool OutputSession::has_tool_calls() const noexcept { return impl_ && !impl_->calls.empty(); }
ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ ? impl_->state.diagnostics : ToolCallParseDiagnostics{};
}
std::uint32_t OutputSession::reasoning_tokens() const noexcept { return impl_ ? impl_->state.reasoning : 0; }
ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (!impl_) { return {}; }
    const State& s = impl_->state;
    return {.configured_budget     = impl_->thinking_budget(),
            .model_thinking_tokens = s.thought,
            .injected_tokens       = s.injected,
            .applied               = s.controls != 0,
            .loop_detected         = s.loop.detected,
            .loop_thinking_tokens  = s.loop.tokens,
            .loop_coverage         = s.loop.coverage,
            .loop_run_on_chars     = s.loop.run_on_chars};
}
std::optional<std::string> OutputSession::matched_stop_string() const {
    return impl_ ? impl_->state.matched_stop : std::nullopt;
}

} // namespace infernix::models::muse_glimmer
