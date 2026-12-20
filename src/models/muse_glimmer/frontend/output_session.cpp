#include "models/muse_glimmer/frontend/output_session.h"

#include "models/output_text.h"
#include "models/reasoning_loop.h"
#include "runtime/contract/execution.h"
#include "text/grammar.h"
#include "text/json_input.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

using Json = nlohmann::ordered_json;
enum class Phase { Between, Header, User, Commentary, Reasoning, Tool };

[[noreturn]] void malformed(std::string_view detail) {
    throw std::invalid_argument("Muse Glimmer malformed generated output: " + std::string(detail));
}

bool consume(std::string_view& body, std::string_view prefix) {
    if (!body.starts_with(prefix)) { return false; }
    body.remove_prefix(prefix.size());
    return true;
}

std::string_view trim(std::string_view body) {
    constexpr std::string_view white = " \t\r\n";
    const auto a = body.find_first_not_of(white);
    if (a == body.npos) { return {}; }
    return body.substr(a, body.find_last_not_of(white) - a + 1);
}

// ATEM parameter bodies are not XML character data. Only names in the quoted attributes
// use the template's five escaping rules. A literal "&amp;" in an argument stays literal.
std::string read_attribute(std::string_view& body) {
    const auto end = body.find('"');
    if (end == body.npos) { malformed("unterminated ATEM attribute"); }
    auto attr = body.substr(0, end);
    body.remove_prefix(end + 1);
    std::string out;
    static constexpr std::array entities{
        std::pair{"&amp;", '&'}, std::pair{"&quot;", '"'}, std::pair{"&#39;", '\''},
        std::pair{"&lt;", '<'}, std::pair{"&gt;", '>'}};
    while (!attr.empty()) {
        if (attr.front() == '&') {
            const auto it = std::find_if(entities.begin(), entities.end(),
                [&](auto entry) { return attr.starts_with(entry.first); });
            if (it == entities.end()) { malformed("unknown ATEM attribute entity"); }
            (void)consume(attr, it->first);
            out += it->second;
            continue;
        }
        if (attr.front() == '\n' || attr.front() == '\r' || attr.front() == '<' || attr.front() == '>') {
            malformed("invalid ATEM attribute");
        }
        out += attr.front();
        attr.remove_prefix(1);
    }
    return out;
}

Json parameter(std::string_view raw, const Json& property) {
    if (property.is_object() && property.contains("type") && property["type"] == "string") {
        return std::string(raw);
    }
    const auto value = trim(raw);
    if (value.empty()) { return std::string(raw); }
    if (text::json_text_nesting(value) > text::kMaxJsonNesting) { malformed("ATEM parameter too deeply nested"); }
    auto parsed = Json::parse(value, nullptr, false);
    if (parsed.is_discarded() || parsed.is_string()) { return std::string(raw); }
    return parsed;
}

GeneratedToolCall parse_atem(std::string_view recipient, std::string_view input, const ToolDeclarations& tools) {
    const auto declaration = tools.schemas.find(std::string(recipient));
    if (declaration == tools.schemas.end() && !tools.allow_undeclared) { malformed("undeclared tool"); }
    Json schema = Json::object();
    if (declaration != tools.schemas.end() && !declaration->second.empty()) {
        schema = Json::parse(declaration->second);
    }
    auto body = trim(input);
    if (!consume(body, "<atem:function_calls>")) { malformed("expected ATEM wrapper"); }
    body = trim(body);
    if (!consume(body, "<atem:invoke name=\"")) { malformed("expected ATEM invocation"); }
    auto name = read_attribute(body);
    if (name != recipient || !consume(body, ">")) { malformed("ATEM name does not match recipient"); }
    body = trim(body);
    Json args = Json::object();
    while (consume(body, "<atem:parameter name=\"")) {
        auto key = read_attribute(body);
        if (!consume(body, ">") || args.contains(key)) { malformed("invalid or repeated ATEM parameter"); }
        // A bare matching close is the frame separator; strings containing a bare complete
        // separator are ambiguous on the wire and must not be silently reinterpreted.
        constexpr std::string_view close = "</atem:parameter>";
        const auto end = body.find(close);
        if (end == body.npos) { malformed("unterminated ATEM parameter"); }
        Json property = Json::object();
        if (schema.is_object() && schema.contains("properties") && schema["properties"].is_object() &&
                schema["properties"].contains(key)) {
            property = schema["properties"][key];
        }
        args[key] = parameter(body.substr(0, end), property);
        body.remove_prefix(end + close.size());
        body = trim(body);
    }
    if (!consume(body, "</atem:invoke>")) { malformed("unterminated ATEM invocation"); }
    body = trim(body);
    if (!consume(body, "</atem:function_calls>") || !trim(body).empty()) {
        malformed("invalid ATEM closing wrapper");
    }
    return {std::move(name), args.dump()};
}

OutputChannel channel(Phase phase) {
    return phase == Phase::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content;
}

struct State {
    Phase phase = Phase::Header;
    // A rendered generation suffix already supplies <|start|>assistant.
    std::string header = "assistant";
    std::string recipient;
    std::string tool_body;
    std::string utf8;
    std::string stop_tail;
    std::optional<std::string> matched_stop;
    std::uint32_t reasoning = 0;
    ToolCallParseDiagnostics diagnostics;
    bool finished = false;
    bool control_pending = false;  // the thinking budget is used up, or the loop guard fired, and the model still reasons
    std::uint32_t controls = 0;    // applied
    std::uint32_t injected = 0;    // tokens of those
    // The reasoning-loop guard (models/reasoning_loop.h), over every reasoning message of the turn.
    std::string loop_partial, loop_tail;
    std::uint32_t loop_next_check = kLoopCheckTokens;
    std::uint32_t loop_tokens     = 0; // reasoning tokens when it fired; 0: it has not
    std::uint32_t loop_run_on     = 0;
    float loop_coverage           = 0.0F;
    bool wrote_content = false;    // a commentary or answer message has text: the next one starts a paragraph
    bool initial_opener() const noexcept { return phase == Phase::Header && header == "assistant"; }
};

struct Preview {
    State next;
    PublishedOutput output;
    std::vector<GeneratedToolCall> calls;
    std::vector<LoopWord> loop_words; // the round's
};

bool feed(Preview& preview, std::string_view bytes, const StopPolicy& policy) {
    auto& s = preview.next;
    auto c = channel(s.phase);
    s.utf8.append(bytes);
    const auto text = consume_generated_utf8(s.utf8);
    s.stop_tail += text;
    std::size_t at = std::string::npos;
    const StopString* winner = nullptr;
    for (const auto& stop : policy.strings) {
        if (stop.channel != c || stop.text.empty()) { continue; }
        const auto found = s.stop_tail.find(stop.text);
        if (found < at) { at = found; winner = &stop; }
    }
    if (winner != nullptr) {
        preview.output.append(c, std::string_view(s.stop_tail).substr(0, at));
        if (winner->include_in_output) { preview.output.append(c, winner->text); }
        s.matched_stop = winner->text;
        s.stop_tail.clear();
        return true;
    }
    const auto hold = stop_hold_size(s.stop_tail, c, policy);
    const auto published = s.stop_tail.size() - hold;
    preview.output.append(c, std::string_view(s.stop_tail).substr(0, published));
    s.stop_tail.erase(0, published);
    return false;
}

bool flush(Preview& p, const StopPolicy& stop) {
    auto& s = p.next;
    if (!s.utf8.empty()) {
        s.utf8.clear();
        if (feed(p, kUtf8Replacement, stop)) { return true; }
    }
    p.output.append(channel(s.phase), s.stop_tail);
    s.stop_tail.clear();
    return false;
}

} // namespace

void PublishedOutput::append(OutputChannel channel_value, std::string_view text) {
    if (text.empty()) { return; }
    if (!deltas_.empty() && deltas_.back().channel == channel_value) {
        deltas_.back().text.append(text);
    } else {
        deltas_.push_back({channel_value, std::string(text)});
    }
}

struct OutputSession::Impl {
    Settings settings;
    State state;
    std::optional<Preview> pending;
    std::vector<GeneratedToolCall> calls;
    std::vector<LoopWord> loop_words; // the committed reasoning's

    explicit Impl(Settings s) : settings(std::move(s)) {
        if (!settings.tokenizer) { throw std::invalid_argument("Muse Glimmer output has no tokenizer"); }
        if (plain() || settings.answer_opened) { state.phase = Phase::User; state.header.clear(); }
    }

    bool plain() const noexcept { return settings.output.raw || settings.raw_prompt; }

    // Opens the message the header names; one it garbled is the answer's.
    void finish_header(Preview& p) const {
        auto& s = p.next;
        constexpr std::string_view lead = "assistant to=";
        auto name = std::string_view(s.header);
        name.remove_prefix(name.starts_with(lead) ? lead.size() : name.size());
        if (name == "self") { s.phase = Phase::Reasoning; }
        else if (name == "commentary") { s.phase = Phase::Commentary; }
        else if (name.empty() || name == "user") { s.phase = Phase::User; }
        else if (!settings.declarations || (!settings.declarations->allow_undeclared &&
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

    // A call that cannot be read, or that the output's limit cut, is published as text.
    void publish_call_text(Preview& p) const {
        auto& s = p.next;
        s.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
        s.phase = Phase::User;
        (void)feed(p, std::exchange(s.tool_body, {}), {});
        s.recipient.clear();
    }

    bool close(Preview& p) const {
        auto& s = p.next;
        if (s.phase == Phase::Header || s.phase == Phase::Between) { // a message that ended before its body
            s.header.clear();
            s.phase = Phase::Between;
            return false;
        }
        if (s.phase == Phase::Tool) {
            try {
                p.calls.push_back(parse_atem(s.recipient, s.tool_body, *settings.declarations));
                ++s.diagnostics.structured_call_count;
                s.tool_body.clear();
                s.recipient.clear();
            } catch (const std::invalid_argument&) {
                publish_call_text(p);
                (void)flush(p, {});
            }
        } else if (flush(p, settings.stop)) {
            return true;
        }
        s.phase = Phase::Between;
        return false;
    }

    FinishReason token(Preview& p, TokenId id) const {
        auto& s = p.next;
        const bool terminal = id == kEos || id == kEndTurn;
        const bool stop = terminal || std::find(settings.stop.token_ids.begin(), settings.stop.token_ids.end(), id)
                                       != settings.stop.token_ids.end();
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
            if (terminal && s.initial_opener()) { return FinishReason::StopToken; }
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
        if (s.phase == Phase::Tool) {
            s.tool_body.append(bytes);
            if (s.tool_body.size() > (1U << 20)) { publish_call_text(p); }
            return FinishReason::None;
        }
        // Commentary is the model's visible text before its calls: the template renders a calling turn's content back as
        // commentary, so a client that returns the content returns the same tokens. (Meta's response template drops it.)
        if (s.phase == Phase::Reasoning) {
            ++s.reasoning;
            if (guarded(s)) {
                append_words(bytes, s.loop_partial, p.loop_words);
                append_tail(bytes, s.loop_tail);
            }
        }
        else { s.wrote_content = true; }
        return feed(p, bytes, settings.stop) ? FinishReason::StopString : FinishReason::None;
    }

    void end(Preview& p, FinishReason reason) const {
        // A limit inside a message's header publishes nothing of it.
        if (reason != FinishReason::Cancelled && p.next.phase != Phase::Between && p.next.phase != Phase::Header) {
            if (p.next.phase == Phase::Tool) { publish_call_text(p); }
            (void)flush(p, settings.stop);
        }
        p.next.control_pending = false;
        p.next.finished = true;
    }

    bool guarded(const State& s) const noexcept {
        return !plain() && settings.thinking.loop != ReasoningLoopAction::Off && s.loop_tokens == 0;
    }
    // Whether the open reasoning must end: it loops (looked at once per kLoopCheckTokens tokens, at the end of a round), or it
    // reasons again after the guard concluded it.
    bool looping(Preview& p) const {
        State& s = p.next;
        if (s.loop_tokens != 0) { return true; }
        if (!guarded(s) || s.reasoning < s.loop_next_check) { return false; }
        s.loop_next_check = (s.reasoning / kLoopCheckTokens + 1) * kLoopCheckTokens;
        double coverage   = 1.0;
        if (!periodic_tail(s.loop_tail)) {
            const std::size_t keep = kLoopHistoryWords - std::min(kLoopHistoryWords, p.loop_words.size());
            std::vector<LoopWord> words(loop_words.end() - static_cast<std::ptrdiff_t>(std::min(keep, loop_words.size())), loop_words.end());
            words.insert(words.end(), p.loop_words.begin(), p.loop_words.end());
            coverage = loop_passage_coverage(words);
        }
        const std::size_t run_on = coverage >= kLoopCoverage ? 0 : longest_hyphen_chain(s.loop_tail);
        if (coverage < kLoopCoverage && run_on < kLoopRunOnChars) { return false; }
        s.loop_tokens   = s.reasoning;
        s.loop_coverage = static_cast<float>(coverage);
        s.loop_run_on   = run_on >= kLoopRunOnChars ? static_cast<std::uint32_t>(run_on) : 0U;
        return true;
    }
    std::optional<std::uint32_t> thinking_budget() const noexcept {
        return plain() ? std::nullopt : settings.thinking.budget;
    }
    const std::vector<TokenId>& control(const State& s) const noexcept {
        return s.controls == 0 || settings.grammar ? *settings.thinking_close : *settings.thinking_answer;
    }
    // The matcher takes a round's accepted tokens tentatively, until the commit. Its sampler drew only legal tokens, so a
    // refusal is a defect: it fails this request alone.
    void accept_grammar(std::span<const TokenId> tokens) const {
        if (!settings.grammar) { return; }
        try {
            settings.grammar->accept(tokens);
        } catch (const std::exception& error) {
            settings.grammar->discard();
            throw runtime::RequestOutputError(std::string("constrained output: ") + error.what());
        }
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
        decision.finish_reason = i.token(p, id);
        if (decision.finished()) { break; }
    }
    if (!decision.finished() && decision.accepted_tokens == remaining) {
        decision.finish_reason = limit_reason;
        i.end(p, limit_reason);
    }
    if (!decision.finished() && p.next.phase == Phase::Reasoning) {
        const auto budget = i.thinking_budget();
        const bool spent  = budget && p.next.reasoning >= *budget;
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
    i.accept_grammar(tokens.first(decision.accepted_tokens));
    i.pending = std::move(p);
    return decision;
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t remaining) const noexcept {
    if (!impl_) { return remaining; }
    const State& s = impl_->state;
    if (s.control_pending) { return 0; }
    const auto budget = impl_->thinking_budget();
    if (!budget || s.phase == Phase::User || s.phase == Phase::Tool || s.phase == Phase::Commentary) { return remaining; }
    // Between messages a round may open the reasoning, whose opener is not a reasoning token, and then use up the budget.
    const std::uint32_t left = *budget - std::min(*budget, s.reasoning);
    const std::uint64_t cap  = s.phase == Phase::Reasoning ? std::uint64_t{left} : std::uint64_t{left} + 1;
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

bool OutputSession::constrained() const noexcept { return impl_ && impl_->settings.grammar; }
runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (!impl_ || impl_->state.finished || impl_->state.phase != Phase::Reasoning || impl_->settings.thinking.end_turn_in_thinking) {
        return {};
    }
    return {.close = kEndMessage, .ends = {kEos, kEndTurn}};
}
void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (constrained()) { impl_->settings.grammar->observe(timings, prepare_seconds); }
}
void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (constrained()) { impl_->settings.grammar->uploaded(bytes); }
}
std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) { return std::nullopt; }
    ConstraintObservation result = impl_->settings.grammar->observation();
    const State& s               = impl_->state;
    result.branch = s.phase == Phase::Tool || s.diagnostics.structured_call_count != 0 ? ConstraintOutputBranch::Tools
                    : s.phase == Phase::User                                          ? ConstraintOutputBranch::Content
                                                                                      : ConstraintOutputBranch::Undecided;
    return result;
}
runtime::MaskFill OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                               std::span<const std::uint32_t*> held) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    const text::GrammarSession::Masks masks = held.empty()
        ? text::GrammarSession::Masks{.dead = impl_->settings.grammar->masks(drafts, words)}
        : impl_->settings.grammar->masks(drafts, words, held);
    return {.dead = masks.dead, .written = masks.written};
}
bool OutputSession::constraint_pending() const noexcept { return constrained() && impl_->settings.grammar->pending(); }
std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return constrained() ? impl_->settings.grammar->failure() : std::exception_ptr{};
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    auto& i = *impl_;
    if (i.pending) { throw std::logic_error("Muse Glimmer terminal preview out of order"); }
    Preview p{.next = i.state};
    if (!p.next.finished && reason != FinishReason::Cancelled) {
        i.end(p, reason);
    } else {
        p.next.finished = true;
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
    for (const TokenId id : tokens) { (void)i.token(p, id); }
    i.accept_grammar(tokens);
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
    if (!i.guarded(i.state) || i.state.finished) {
        i.loop_words = {};
    } else {
        i.loop_words.insert(i.loop_words.end(), p.loop_words.begin(), p.loop_words.end());
        if (i.loop_words.size() > 2 * kLoopHistoryWords) {
            i.loop_words.erase(i.loop_words.begin(), i.loop_words.end() - static_cast<std::ptrdiff_t>(kLoopHistoryWords));
        }
    }
    if (i.settings.grammar) { i.settings.grammar->confirm(); }
    return std::move(p.output);
}

void OutputSession::discard_preview() {
    if (!impl_) { return; }
    if (impl_->settings.grammar) { impl_->settings.grammar->discard(); }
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
            .model_thinking_tokens = s.reasoning,
            .injected_tokens       = s.injected,
            .applied               = s.controls != 0,
            .loop_detected         = s.loop_tokens != 0,
            .loop_thinking_tokens  = s.loop_tokens,
            .loop_coverage         = s.loop_coverage,
            .loop_run_on_chars     = s.loop_run_on};
}
std::optional<std::string> OutputSession::matched_stop_string() const {
    return impl_ ? impl_->state.matched_stop : std::nullopt;
}

} // namespace infernix::models::muse_glimmer
