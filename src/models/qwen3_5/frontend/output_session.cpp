#include "models/qwen3_5/frontend/output_session.h"
#include "models/output_text.h"
#include "models/reasoning_loop.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "text/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "runtime/contract/execution.h"
#include "text/unicode.h"
#include "text/grammar.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5 {
namespace {
namespace fi                                = frontend;
using models::consume_generated_utf8;
using models::kUtf8Replacement;
using models::stop_hold_size;

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

void append_delta(PublishedOutput& output, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text += text;
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

// The presentation of the reasoning and answer channels. Where the reasoning ends is the turn's ReasoningCursor's
// (OutputSession::Impl::framing): `in_reasoning` is the reasoning channel's state, which closes at the cursor's close
// token and is never open in raw output (which publishes the reasoning's bytes as they are).
struct DecoderState {
    std::string utf8_pending;
    std::array<std::string, 2> stop_pending;
    // Bytes fed to each channel's stream, publication order (tool-call token offsets).
    std::array<std::uint64_t, 2> channel_bytes{};
    bool in_reasoning            = false;
    bool strip_content_leading   = false;
    // The constrained route's framing, which the grammar makes exact: the template's line break before the close
    // token and its separator after it are framing, not text. Otherwise the answer's leading white space is stripped.
    bool exact_reasoning_framing = false;
    // The template's close begins with a line break (ReasoningFormat::line_break).
    bool reasoning_line_break = true;
    // Exact framing with that line break: a line break the reasoning ended on, held until the next token shows
    // whether it frames the close token.
    bool reasoning_line_break_held = false;
    bool terminal                  = false;
    std::uint64_t decoded_bytes    = 0;
    std::uint32_t reasoning_tokens = 0;
    // The tokens of the canonical thinking phase (the reasoning cursor's), whatever the output shows: raw output
    // counts them as split output does (DR-367: the n-gram archive keys on it).
    std::uint32_t canonical_reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
    // Inside a tool call in the answer stop strings do not match: a call's arguments are the tool's data, not the
    // answer (vLLM #64088). A call opens at the byte where the tool-call decoder's reader opens one (CallMarkers: the
    // model's `<tool_call>` token unless quoted in Markdown code, and on free tool output a bare `<function=`,
    // `<invoke` or `<function_calls>` marker), and ends at its closer: `</tool_call>` after the token, the marker's own
    // closer after a bare marker. A call the open call's value quotes (a `<tool_call>` token, format white space, then
    // `<function` or `<invoke`: a document showing the format) ends at its own `</tool_call>`, the calls it quotes in
    // turn nested, as the decoder reads it (quoted_call_at, quoted_call_end), so its closer does not end the open
    // call. Closing lines a value spells without a token stay the forward reading: they end the call there (the
    // decoder tells them apart by what follows, which a stream has not seen). A `</think>` token inside a call is that
    // call's text too, and stray framing outside one. Read when the turn may hold calls or the policy has stop
    // strings (`calls` empty otherwise). `call_close` is the open call's closer (empty: none open), `call_tail` its
    // last bytes, enough to see a closer split by tokens; `quoted_calls` the quoted calls open inside it,
    // `quote_skip` the bytes left of a `<tool_call>` token inside it, and `quote_probe` the bytes after that token
    // (format white space aside) while they may still begin a function opener.
    std::optional<fi::CallMarkers> calls;
    std::string_view call_close;
    std::string call_tail;
    std::uint32_t quoted_calls = 0;
    std::size_t quote_skip     = 0;
    std::optional<std::string> quote_probe;
    bool opened_by_token = false; // the open call's first byte, still to read, is the token that opened it
};

inline constexpr std::string_view kToolCallClose = "</tool_call>";

// The next span of `content` from `at`, up to the returned end: answer text up to the byte that opens a call
// (`call` false), or a call's bytes up to and including its closer (`call` true). `tokens`: the offsets in `content`
// at which the model's `<tool_call>` token starts, ascending.
std::size_t next_call_span(DecoderState& state, std::string_view content, std::size_t at,
                           std::span<const std::size_t> tokens, bool& call) {
    call = !state.call_close.empty();
    if (!call) {
        auto token = std::lower_bound(tokens.begin(), tokens.end(), at);
        for (std::size_t open = at; open < content.size(); ++open) {
            while (token != tokens.end() && *token < open) { ++token; }
            const fi::CallMarkers::Open opened =
                state.calls->step(content[open], token != tokens.end() && *token == open, nullptr);
            if (opened == fi::CallMarkers::Open::None) { continue; }
            // The opening byte (the token's first, a bare marker's last) is the call's.
            state.call_close      = opened == fi::CallMarkers::Open::Token ? kToolCallClose : state.calls->bare_close();
            state.opened_by_token = opened == fi::CallMarkers::Open::Token;
            state.calls->enter_call();
            return open;
        }
        return content.size();
    }
    const std::size_t keep = std::max(state.call_close.size(), kToolCallClose.size());
    auto token             = std::lower_bound(tokens.begin(), tokens.end(), at);
    if (state.opened_by_token) { // the call's own token is no quoted call
        if (token != tokens.end() && *token == at) { ++token; }
        state.opened_by_token = false;
    }
    for (std::size_t i = at; i < content.size(); ++i) {
        const char byte = content[i];
        if (token != tokens.end() && *token == i) { // a `<tool_call>` token inside the call: a quoted call, if one opens
            state.quote_skip = fi::kToolCallOpen.size();
            state.quote_probe.reset();
            ++token;
        }
        if (state.quote_skip > 0) {
            if (--state.quote_skip == 0) { state.quote_probe.emplace(); }
        } else if (state.quote_probe && byte != ' ' && byte != '\t' && byte != '\r' && byte != '\n') {
            state.quote_probe->push_back(byte);
            const std::string_view probe = *state.quote_probe;
            if (probe == "<function" || probe == "<invoke") {
                ++state.quoted_calls;
                state.quote_probe.reset();
            } else if (!std::string_view("<function").starts_with(probe) && !std::string_view("<invoke").starts_with(probe)) {
                state.quote_probe.reset(); // no function follows the token: not a quoted call
            }
        }
        state.call_tail.push_back(byte);
        if (state.call_tail.size() > keep) { state.call_tail.erase(0, state.call_tail.size() - keep); }
        if (state.quoted_calls > 0) {
            if (std::string_view(state.call_tail).ends_with(kToolCallClose)) {
                --state.quoted_calls; // a quoted call's closer
                state.call_tail.clear();
            }
            continue;
        }
        if (std::string_view(state.call_tail).ends_with(state.call_close)) {
            state.call_close = {};
            state.call_tail.clear();
            state.quote_skip = 0;
            state.quote_probe.reset();
            return i + 1;
        }
    }
    return content.size();
}

// Reads the client's prefix a request continues for its calls: each `<tool_call>` it spells is an opener, as the
// tool-call decoder reads it (ToolCallOutputDecoder::initialize_continuation), so a call the prefix left open keeps
// stop strings off from the first generated byte.
void read_continuation_calls(DecoderState& state, std::string_view prefix) {
    if (!state.calls) { return; }
    std::vector<std::size_t> openers;
    for (std::size_t at = prefix.find(fi::kToolCallOpen); at != std::string_view::npos;
         at = prefix.find(fi::kToolCallOpen, at + 1)) {
        openers.push_back(at);
    }
    bool call = false;
    for (std::size_t at = 0; at < prefix.size();) { at = next_call_span(state, prefix, at, openers, call); }
}

// The thinking's budget and loop guard, which count the tokens the turn's ReasoningCursor reads as reasoning.
struct SemanticThinkingState {
    std::optional<std::uint32_t> budget;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool control_pending                = false;
    bool applied                        = false;
    // Reasoning-loop guard: the words of the round being previewed (the committed history lives in
    // OutputSession::Impl, outside the per-round copy), a word cut by the last token, the recent
    // reasoning the periodic-tail check reads, the next check and what fired.
    ReasoningLoopAction loop = ReasoningLoopAction::Off;
    std::string loop_partial;
    std::string loop_tail;
    std::vector<LoopWord> loop_round;
    std::uint32_t loop_next_check      = kLoopCheckTokens;
    bool loop_detected                 = false;
    std::uint32_t loop_thinking_tokens = 0;
    float loop_coverage                = 0.0F;
    std::uint32_t loop_run_on_chars    = 0;
};

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

void feed_channel(DecoderState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }

            PublishedOutput candidate = emitted;
            append_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { append_delta(candidate, channel, stop.text); }
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, policy);
    append_delta(emitted, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
    state.channel_bytes[channel_index(channel)] += text.size();
}

void close_channel(DecoderState& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    append_delta(emitted, channel, std::move(pending));
    pending.clear();
}

// `token_at`: where the model's `<tool_call>` token starts in `text` (npos: none does).
void feed_content(DecoderState& state, std::string_view text, std::size_t token_at, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    std::size_t begin = 0;
    if (state.strip_content_leading) {
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        if (begin < text.size()) { state.strip_content_leading = false; }
    }
    const std::string_view content = text.substr(begin);
    if (!state.calls) {
        feed_channel(state, OutputChannel::Content, content, policy, emitted, committed_tokens, best_match);
        return;
    }
    // The answer's bytes are matched as they come, up to the byte that opens a call; a call's bytes publish as they
    // come, unmatched, up to and including its closer, after which matching resumes. Bytes the answer held before the
    // opening byte (a stop string's possible start) publish with the call's, unmatched.
    static const StopPolicy kNoStops{};
    const std::array<std::size_t, 1> token{token_at - begin}; // the token's `<` is not stripped white space
    const std::span<const std::size_t> tokens =
        token_at == std::string_view::npos ? std::span<const std::size_t>{} : std::span<const std::size_t>(token);
    for (std::size_t at = 0; at < content.size();) {
        bool call             = false;
        const std::size_t end = next_call_span(state, content, at, tokens, call);
        feed_channel(state, OutputChannel::Content, content.substr(at, end - at), call ? kNoStops : policy, emitted,
                     committed_tokens, call ? nullptr : best_match);
        at = end;
    }
}

void feed_reasoning(DecoderState& state, std::string_view text, const StopPolicy& policy,
                    PublishedOutput& emitted, std::uint32_t committed_tokens,
                    StopMatch* best_match) {
    if (text.empty()) { return; }
    if (!state.exact_reasoning_framing || !state.reasoning_line_break ||
        (!state.reasoning_line_break_held && text.back() != '\n')) {
        feed_channel(state, OutputChannel::Reasoning, text, policy, emitted, committed_tokens,
                     best_match);
        return;
    }
    // Exact framing: the line break right before the close token is framing, so a line break the
    // reasoning ends on waits for the next token.
    std::string held = state.reasoning_line_break_held ? "\n" : "";
    held.append(text);
    state.reasoning_line_break_held = held.back() == '\n';
    if (state.reasoning_line_break_held) { held.pop_back(); }
    feed_channel(state, OutputChannel::Reasoning, held, policy, emitted, committed_tokens,
                 best_match);
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       PublishedOutput& emitted, std::uint32_t committed_tokens,
                       StopMatch* best_match, std::size_t token_at = std::string_view::npos) {
    if (state.in_reasoning) {
        feed_reasoning(state, text, policy, emitted, committed_tokens, best_match);
    } else {
        feed_content(state, text, token_at, policy, emitted, committed_tokens, best_match);
    }
}

// The model's close token ends the reasoning wherever it appears, followed by a line break or not;
// its bytes are framing. The same spelling from ordinary text tokens stays reasoning.
void close_reasoning(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                     std::uint32_t committed_tokens, StopMatch* best_match) {
    if (!state.utf8_pending.empty()) {
        // The close cuts a code point the reasoning left incomplete.
        state.utf8_pending.clear();
        feed_reasoning(state, kUtf8Replacement, policy, emitted, committed_tokens, best_match);
    }
    state.reasoning_line_break_held = false;
    close_channel(state, OutputChannel::Reasoning, emitted);
    state.in_reasoning          = false;
    state.strip_content_leading = !state.exact_reasoning_framing;
}

// One token's presentation bytes. `framing`: what the token was to the turn's ReasoningCursor (its close ends the
// reasoning channel; under exact framing its separator bytes are not text).
void feed_token(DecoderState& state, const fi::ReasoningCursor::Step& framing, bool tool_call_open,
                std::string_view bytes, const StopPolicy& policy, PublishedOutput& emitted,
                std::uint32_t committed_tokens, StopMatch* best_match) {
    if (framing.closed && state.in_reasoning) {
        close_reasoning(state, policy, emitted, committed_tokens, best_match);
        return;
    }
    // Separator bytes are ASCII and lead the tokens right after the close, so no code point is pending here.
    if (state.exact_reasoning_framing) { bytes.remove_prefix(std::min(framing.separator, bytes.size())); }
    state.utf8_pending.append(bytes);
    const std::string text = consume_generated_utf8(state.utf8_pending);
    // The `<tool_call>` token is ASCII, so its bytes end the decoded text (as record_tool_call reads them).
    const std::size_t token_at = tool_call_open && !bytes.empty() && std::string_view(text).ends_with(bytes)
                                     ? text.size() - bytes.size()
                                     : std::string_view::npos;
    feed_decoded_text(state, text, policy, emitted, committed_tokens, best_match, token_at);
}

void terminalize(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                 std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // A token budget can end between byte-level tokens of one code point.
        // Publish the standard replacement character rather than an invalid
        // UTF-8 suffix; the logical token prefix remains exact.
        state.utf8_pending.clear();
        feed_decoded_text(state, kUtf8Replacement, policy, emitted, committed_tokens, nullptr);
    }
    if (state.in_reasoning) {
        // A turn that ends inside its reasoning keeps every byte of it there.
        if (state.reasoning_line_break_held) {
            state.reasoning_line_break_held = false;
            feed_channel(state, OutputChannel::Reasoning, "\n", policy, emitted, committed_tokens,
                         nullptr);
        }
        close_channel(state, OutputChannel::Reasoning, emitted);
    }
    close_channel(state, OutputChannel::Content, emitted);
    state.stop_pending = {};
    state.terminal     = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.reasoning_line_break_held = false;
    state.stop_pending              = {};
    state.terminal                  = true;
    return state;
}

} // namespace

class OutputSession::Impl {
public:
    Impl(std::shared_ptr<const text::Tokenizer> tokenizer_, fi::OutputMarkerTokens markers_,
         const fi::ReasoningFormat& reasoning_format, StopPolicy policy_, OutputOptions output,
         bool starts_in_reasoning,
         ThinkingControlOptions thinking,
         std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens_,
         std::shared_ptr<const fi::ToolCallOutputContract> tool_call_output_,
         std::unique_ptr<text::GrammarSession> grammar_, std::string_view continuation,
         bool combined_)
        : tokenizer(std::move(tokenizer_)), markers(markers_), policy(std::move(policy_)),
          thinking_control_tokens(std::move(thinking_control_tokens_)),
          preserve_special(output.raw || output.preserve_special_tokens),
          split_reasoning(starts_in_reasoning && !output.raw),
          collect_open_reasoning(split_reasoning && output.tolerant_tool_calls &&
                                 tool_call_output_ != nullptr &&
                                 !tool_call_output_->constrained && grammar_ == nullptr),
          withhold_tool_call(!output.raw && tool_call_output_ != nullptr && markers_.tool_call >= 0),
          tool_call_output(output.raw ? nullptr : std::move(tool_call_output_),
                           output.tool_name_max_length, output.tolerant_tool_calls),
          grammar(std::move(grammar_)), combined(combined_) {
        if (thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        // Raw output is one content channel: a reasoning stop would be matched against a channel no text reaches,
        // so it would never stop the request. Refused rather than ignored (RX-956).
        if (output.raw && std::ranges::any_of(policy.strings, [](const StopString& stop) {
                return stop.channel == OutputChannel::Reasoning;
            })) {
            throw std::invalid_argument("a reasoning stop string needs split output; raw output has one channel");
        }
        state.in_reasoning            = split_reasoning;
        state.exact_reasoning_framing = grammar != nullptr && split_reasoning;
        state.reasoning_line_break    = reasoning_format.line_break();
        if (!policy.strings.empty() || withhold_tool_call) { state.calls = tool_call_output.call_markers(); }
        semantic.budget      = thinking.budget;
        semantic.loop        = thinking.loop;
        end_turn_in_thinking = thinking.end_turn_in_thinking;
        // The cursor reads every response that starts in thinking, raw output included: the request log
        // reports the model's own thinking tokens (model_thinking_tokens), so they are counted without a
        // budget too (NInfer Neroued/ninfer#373; the count used to stay 0 unless a budget was set). The
        // budget caps it and the loop guard reads it.
        framing = fi::ReasoningCursor(starts_in_reasoning, reasoning_format);
        if (!continuation.empty()) {
            saw_content = true;
            // The client's prefix: a `<tool_call>` it spells is the opener it continues.
            if (combined)
                branch = continuation.starts_with(fi::kToolCallOpen)
                             ? ConstraintOutputBranch::Tools
                             : ConstraintOutputBranch::Content;
            if (!combined || branch == ConstraintOutputBranch::Tools) {
                tool_call_output.initialize_continuation(continuation);
                read_continuation_calls(state, continuation);
            }
        }
    }

    // The repeated-passage coverage of the committed thinking plus the previewed round's words (the
    // digit-folded one where that alone fires the guard).
    [[nodiscard]] double loop_coverage(const std::vector<LoopWord>& round) const {
        const std::size_t keep = kLoopHistoryWords > round.size() ? kLoopHistoryWords - round.size() : 0;
        std::vector<LoopWord> words(loop_words.end() - static_cast<std::ptrdiff_t>(std::min(keep, loop_words.size())),
                                    loop_words.end());
        words.insert(words.end(), round.begin(), round.end());
        return loop_passage_coverage(words);
    }

    // Notes where a previewed `<tool_call>` token's bytes start in its channel's stream. The token
    // is ASCII, so its bytes are the last ones the presentation decoder just fed.
    void record_tool_call(TokenId token, std::string_view bytes) {
        if (token != markers.tool_call || bytes.empty()) { return; }
        const std::size_t channel = preview_state.in_reasoning ? 0 : 1;
        preview_tool_call_tokens[channel].push_back(preview_state.channel_bytes[channel] -
                                                    bytes.size());
    }

    // The `<tool_call>` tokens that start in the next `size` published bytes of a channel, relative
    // to those bytes.
    [[nodiscard]] std::vector<std::size_t> take_tool_calls(std::size_t channel, std::size_t size) {
        const std::uint64_t begin = published_bytes[channel];
        published_bytes[channel] += size;
        std::vector<std::uint64_t>& pending = tool_call_tokens[channel];
        std::vector<std::size_t> taken;
        std::size_t used = 0;
        for (; used < pending.size() && pending[used] < published_bytes[channel]; ++used) {
            if (pending[used] >= begin) {
                taken.push_back(static_cast<std::size_t>(pending[used] - begin));
            }
        }
        pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(used));
        return taken;
    }

    void clear_preview_tool_calls() noexcept {
        for (auto& tokens : preview_tool_call_tokens) { tokens.clear(); }
    }

    // Moves the committed round's words into the history (bounded); drops it once thinking ends.
    void commit_loop_words() {
        if (!framing.reasoning() || semantic.loop == ReasoningLoopAction::Off || semantic.loop_detected) {
            loop_words.clear();
            loop_words.shrink_to_fit();
            semantic.loop_round.clear();
            semantic.loop_tail.clear();
            return;
        }
        loop_words.insert(loop_words.end(), semantic.loop_round.begin(), semantic.loop_round.end());
        semantic.loop_round.clear();
        if (loop_words.size() > 2 * kLoopHistoryWords) {
            loop_words.erase(loop_words.begin(),
                             loop_words.end() - static_cast<std::ptrdiff_t>(kLoopHistoryWords));
        }
    }

    std::shared_ptr<const text::Tokenizer> tokenizer;
    fi::OutputMarkerTokens markers;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool preserve_special     = false;
    bool split_reasoning      = false;
    bool end_turn_in_thinking = false; // ThinkingControlOptions::end_turn_in_thinking
    // Tolerant tool output keeps the open thinking so a turn that ends inside it can still return
    // the calls stranded there; the text is dropped once the thinking closes.
    bool collect_open_reasoning = false;
    // A row that declares tools may not open a call while its thinking is open (ReasoningBan::withheld), on every
    // route: the constrained tool grammars already withhold `<tool_call>` there (NS-01), and on the unconstrained
    // route a call inside thinking left the turn unable to end (candidates WD-40; vLLM #55420).
    bool withhold_tool_call = false;
    std::string open_reasoning;
    std::vector<std::size_t> open_reasoning_tool_calls;
    // Per channel: the stream offsets of `<tool_call>` tokens committed but not yet published,
    // those of the previewed round, and the bytes published so far.
    std::array<std::vector<std::uint64_t>, 2> tool_call_tokens;
    std::array<std::vector<std::uint64_t>, 2> preview_tool_call_tokens;
    std::array<std::uint64_t, 2> published_bytes{};
    DecoderState state;
    DecoderState preview_state;
    SemanticThinkingState semantic;
    SemanticThinkingState preview_semantic;
    std::vector<LoopWord> loop_words; // committed thinking words (reasoning-loop guard)
    // The turn's reasoning framing: where the reasoning ends (the channels, the thinking count and controls) and
    // the token after which a re-rendered prompt leaves the output (its canonical end).
    fi::ReasoningCursor framing;
    fi::ReasoningCursor preview_framing;
    std::optional<std::uint32_t> preview_execution_split_after;
    PublishedOutput preview_output;
    fi::ToolCallOutputDecoder tool_call_output;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    bool preview_ready                 = false;
    FinishReason preview_finish_reason = FinishReason::None;
    std::unique_ptr<text::GrammarSession> grammar;
    bool combined                 = false;
    bool saw_content              = false;
    ConstraintOutputBranch branch = ConstraintOutputBranch::Undecided;

    // A refusal fails this request only (runtime::RequestOutputError), never the Engine.
    void accept_grammar(std::span<const TokenId> tokens) {
        if (!grammar) { return; }
        try {
            grammar->accept(tokens);
        } catch (const std::exception& error) {
            grammar->discard();
            throw runtime::RequestOutputError(std::string("constrained output: ") + error.what());
        } catch (...) {
            grammar->discard();
            throw runtime::RequestOutputError("constrained output: the grammar refused a token");
        }
    }
};

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)),
      tool_calls_(std::exchange(other.tool_calls_, {})) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_     = std::move(other.values_);
        size_       = std::exchange(other.size_, 0);
        tool_calls_ = std::exchange(other.tool_calls_, {});
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (std::size_t index = 0; index < size_; ++index) { values_[index] = {}; }
    size_ = 0;
    tool_calls_.clear();
}

void PublishedOutput::push_back(OutputDelta value) {
    if (size_ == values_.size()) {
        throw std::logic_error("output decoder produced more than two channel transitions");
    }
    values_[size_++] = std::move(value);
}

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(
    std::shared_ptr<const text::Tokenizer> tokenizer, frontend::OutputMarkerTokens markers,
    const frontend::ReasoningFormat& reasoning_format, StopPolicy policy, OutputOptions output,
    bool starts_in_reasoning,
    ThinkingControlOptions thinking,
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output,
    std::unique_ptr<text::GrammarSession> grammar, std::string_view continuation, bool combined)
    : impl_(std::make_unique<Impl>(std::move(tokenizer), markers, reasoning_format, std::move(policy), output,
                                   starts_in_reasoning, thinking,
                                   std::move(thinking_control_tokens), std::move(tool_call_output),
                                   std::move(grammar), continuation, combined)) {}

bool OutputSession::constrained() const noexcept { return impl_ && impl_->grammar != nullptr; }

runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (!impl_ || impl_->end_turn_in_thinking || !impl_->framing.reasoning() || impl_->markers.reasoning_close < 0 ||
        impl_->markers.turn_ends[0] < 0) {
        return {};
    }
    return {.close    = impl_->markers.reasoning_close,
            .ends     = {impl_->markers.turn_ends[0], impl_->markers.turn_ends[1]},
            .withheld = impl_->withhold_tool_call ? impl_->markers.tool_call : TokenId{-1}};
}

void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (constrained()) impl_->grammar->observe(timings, prepare_seconds);
}

void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (constrained()) impl_->grammar->uploaded(bytes);
}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) return {};
    auto result = impl_->grammar->observation();
    if (impl_->combined)
        result.branch = impl_->branch;
    else if (impl_->tool_call_output.in_tool_region() || !impl_->tool_calls.empty())
        result.branch = ConstraintOutputBranch::Tools;
    else if (impl_->saw_content || (!impl_->state.in_reasoning && result.complete))
        result.branch = ConstraintOutputBranch::Content;
    return result;
}

runtime::MaskFill OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                               std::span<const std::uint32_t*> held) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    const text::GrammarSession::Masks masks = impl_->grammar->masks(drafts, words, held);
    return {.dead = masks.dead, .written = masks.written};
}

bool OutputSession::constraint_pending() const noexcept {
    return constrained() && impl_->grammar->pending();
}

std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return constrained() ? impl_->grammar->failure() : std::exception_ptr{};
}

void OutputSession::discard_preview() {
    if (impl_->grammar) { impl_->grammar->discard(); }
    impl_->preview_ready = false;
    impl_->preview_output.clear();
    impl_->clear_preview_tool_calls();
}

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (impl_->semantic.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    impl_->preview_state    = impl_->state;
    impl_->preview_semantic = impl_->semantic;
    impl_->preview_framing  = impl_->framing;
    impl_->preview_execution_split_after.reset();
    impl_->preview_output.clear();
    impl_->clear_preview_tool_calls();

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation =
                                  runtime::ContinuationAction::Decode) {
        if (reason != FinishReason::None) { impl_->preview_semantic.control_pending = false; }
        if (impl_->preview_execution_split_after && *impl_->preview_execution_split_after > count) {
            throw std::logic_error("prefix execution split exceeds the accepted token prefix");
        }
        impl_->accept_grammar(tokens.first(count));
        impl_->preview_finish_reason = reason;
        impl_->preview_ready         = true;
        return runtime::OutputDecision{
            .accepted_tokens              = count,
            .finish_reason                = reason,
            .continuation                 = continuation,
            .prefix_execution_split_after = impl_->preview_execution_split_after,
        };
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count          = static_cast<std::uint32_t>(index + 1);
        const TokenId token                = tokens[index];
        const text::DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        const bool reasoning_close         = token == impl_->markers.reasoning_close;
        const fi::ReasoningCursor::Step framing = impl_->preview_framing.step(reasoning_close, decoded.bytes);
        if (framing.canonical) { impl_->preview_execution_split_after = count; }

        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        // The close token is the last thinking token; its spelling in ordinary tokens is not.
        if (framing.reasoning) { ++impl_->preview_state.canonical_reasoning_tokens; }
        if (framing.reasoning) {
            ++impl_->preview_semantic.model_thinking_tokens;
            if (impl_->preview_semantic.budget &&
                impl_->preview_semantic.model_thinking_tokens > *impl_->preview_semantic.budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
            if (impl_->preview_semantic.loop != ReasoningLoopAction::Off &&
                !impl_->preview_semantic.loop_detected) {
                append_words(decoded.bytes, impl_->preview_semantic.loop_partial,
                             impl_->preview_semantic.loop_round);
                append_tail(decoded.bytes, impl_->preview_semantic.loop_tail);
            }
            if (framing.closed) { impl_->preview_semantic.control_pending = false; }
        }

        const bool stop_token =
            std::find(impl_->policy.token_ids.begin(), impl_->policy.token_ids.end(), token) !=
            impl_->policy.token_ids.end();
        // A stop ID that is not published ends the turn before its text is read: its bytes neither complete a stop
        // string nor publish, and the text before it settles with its held suffix.
        if (stop_token && !impl_->policy.publish_stop_token) {
            terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
            return complete(count, FinishReason::StopToken);
        }

        StopMatch match;
        // The close token after the reasoning has closed (or in a turn without reasoning) is the model's stray
        // framing, not answer text: it publishes nothing unless special tokens are preserved (raw output), and so it
        // never enters the history a client sends back (NU-08; NVIDIA flare #162 measured it in 11-14 of 373 GLM-5.3
        // replies). Its spelling in ordinary tokens stays text, as everywhere. Inside a tool call it is what the call
        // quotes (an edit of a chat template), which the constrained route's masks read as the value's text too.
        const bool stray_close = reasoning_close && !impl_->preview_state.in_reasoning && !impl_->preserve_special &&
                                 impl_->preview_state.call_close.empty();
        const std::string_view bytes =
            stray_close || (!impl_->preserve_special && decoded.special) ? std::string_view{} : decoded.bytes;
        feed_token(impl_->preview_state, framing, token == impl_->markers.tool_call, bytes, impl_->policy,
                   impl_->preview_output, count, &match);

        if (match.found) {
            impl_->preview_state = terminal_state(std::move(impl_->preview_state));
            impl_->preview_state.matched_stop_order = match.declaration_order;
            impl_->preview_output                   = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
            return complete(count, FinishReason::StopToken);
        }
        impl_->record_tool_call(token, bytes);
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
        return complete(count, limit_reason);
    }
    if (impl_->preview_framing.reasoning() && impl_->preview_semantic.budget &&
        impl_->preview_semantic.model_thinking_tokens == *impl_->preview_semantic.budget) {
        impl_->preview_semantic.control_pending = true;
        return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
    }
    // Reasoning-loop guard: once per kLoopCheckTokens thinking tokens, where a round ends (model_token_budget_remaining).
    SemanticThinkingState& semantic = impl_->preview_semantic;
    if (semantic.loop != ReasoningLoopAction::Off && impl_->preview_framing.reasoning() && !semantic.applied &&
        !semantic.loop_detected && semantic.model_thinking_tokens >= semantic.loop_next_check) {
        semantic.loop_next_check = (semantic.model_thinking_tokens / kLoopCheckTokens + 1) * kLoopCheckTokens;
        // Strata reads a periodic tail as full coverage before its word measure; thinking that repeats
        // nothing can still be a hyphen-joined run-on (Strata #5218).
        const double coverage =
            periodic_tail(semantic.loop_tail) ? 1.0 : impl_->loop_coverage(semantic.loop_round);
        const std::size_t run_on = coverage >= kLoopCoverage ? 0 : longest_hyphen_chain(semantic.loop_tail);
        if (coverage >= kLoopCoverage || run_on >= kLoopRunOnChars) {
            semantic.loop_detected        = true;
            semantic.loop_thinking_tokens = semantic.model_thinking_tokens;
            semantic.loop_coverage        = static_cast<float>(coverage);
            semantic.loop_run_on_chars    = run_on >= kLoopRunOnChars ? static_cast<std::uint32_t>(run_on) : 0U;
            const std::uint64_t control =
                impl_->thinking_control_tokens ? impl_->thinking_control_tokens->size() : 0U;
            const std::uint64_t remaining = total_budget_remaining - count;
            if (semantic.loop == ReasoningLoopAction::Conclude && control > 0 && remaining >= control + 1U) {
                semantic.control_pending = true;
                return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
            }
            terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
            return complete(count, FinishReason::OutputLimit);
        }
    }
    return complete(count, FinishReason::None);
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ != nullptr && impl_->semantic.control_pending) { return 0; } // a budget's or the loop guard's
    if (impl_ == nullptr || !impl_->framing.reasoning() || impl_->semantic.applied) { return total_budget_remaining; }
    const SemanticThinkingState& semantic = impl_->semantic;
    std::uint32_t remaining               = total_budget_remaining;
    if (semantic.budget) {
        if (semantic.model_thinking_tokens >= *semantic.budget) { return 0; }
        remaining = std::min(remaining, *semantic.budget - semantic.model_thinking_tokens);
    }
    // The loop guard reads the thinking at the end of a round: one that crossed its next check would move it with the
    // drafts, and speculation may not change a request's output (--reproducible).
    if (semantic.loop != ReasoningLoopAction::Off && !semantic.loop_detected) {
        remaining = std::min(remaining, tokens_to_loop_check(semantic.loop_next_check, semantic.model_thinking_tokens));
    }
    return remaining;
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->semantic.control_pending || !impl_->thinking_control_tokens) {
        return {};
    }
    return *impl_->thinking_control_tokens;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || tokens.size() != expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }

    impl_->preview_state    = impl_->state;
    impl_->preview_semantic = impl_->semantic;
    impl_->preview_framing  = impl_->framing;
    impl_->preview_execution_split_after.reset();
    impl_->preview_output.clear();
    impl_->clear_preview_tool_calls();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const TokenId token                = tokens[index];
        const text::DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        const fi::ReasoningCursor::Step framing =
            impl_->preview_framing.step(token == impl_->markers.reasoning_close, decoded.bytes);
        if (framing.canonical) { impl_->preview_execution_split_after = static_cast<std::uint32_t>(index + 1U); }
        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        if (framing.reasoning) { ++impl_->preview_state.canonical_reasoning_tokens; }
        const std::string_view presentation_bytes =
            !impl_->preserve_special && decoded.special ? std::string_view{} : decoded.bytes;
        feed_token(impl_->preview_state, framing, token == impl_->markers.tool_call, presentation_bytes,
                   impl_->policy,
                   impl_->preview_output, static_cast<std::uint32_t>(index + 1), nullptr);
        impl_->record_tool_call(token, presentation_bytes);
    }
    if (impl_->preview_framing.reasoning()) {
        throw std::logic_error("canonical thinking control did not close the thinking phase");
    }
    if (impl_->split_reasoning && impl_->preview_state.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the reasoning channel");
    }
    impl_->preview_semantic.control_pending = false;
    impl_->preview_semantic.applied         = true;
    impl_->preview_semantic.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    impl_->accept_grammar(tokens);
    impl_->preview_finish_reason = FinishReason::None;
    impl_->preview_ready         = true;
    return runtime::OutputDecision{
        .accepted_tokens              = static_cast<std::uint32_t>(tokens.size()),
        .prefix_execution_split_after = impl_->preview_execution_split_after,
    };
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (!impl_->semantic.budget || !impl_->framing.reasoning() ||
        effective_output_tokens <= *impl_->semantic.budget) {
        return;
    }
    const std::uint64_t remaining =
        static_cast<std::uint64_t>(effective_output_tokens) - *impl_->semantic.budget;
    const std::uint64_t required = thinking_close_tokens(impl_->thinking_control_tokens->size());
    if (remaining < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control "
            "suffix and one post-close model token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->preview_state    = impl_->state;
    impl_->preview_semantic = impl_->semantic;
    impl_->preview_framing  = impl_->framing;
    impl_->preview_execution_split_after.reset();
    impl_->preview_semantic.control_pending = false;
    impl_->preview_output.clear();
    impl_->clear_preview_tool_calls();
    terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, 0);
    impl_->preview_finish_reason = reason;
    impl_->preview_ready         = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    // A commit without a preview is the Engine's own protocol error: thrown, so the commit's caller fails this
    // request (EngineCore::commit_output) or the worker answers every request, rather than the process aborting.
    if (impl_ == nullptr || !impl_->preview_ready) {
        throw std::logic_error("output session: commit_preview without a preview to commit");
    }
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    swap(impl_->semantic, impl_->preview_semantic);
    swap(impl_->framing, impl_->preview_framing);
    impl_->commit_loop_words();
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->preview_ready = false;

    if (impl_->grammar) impl_->grammar->confirm();

    for (std::size_t channel = 0; channel < impl_->tool_call_tokens.size(); ++channel) {
        auto& previewed = impl_->preview_tool_call_tokens[channel];
        impl_->tool_call_tokens[channel].insert(impl_->tool_call_tokens[channel].end(),
                                                previewed.begin(), previewed.end());
        previewed.clear();
    }
    for (OutputDelta& delta : output) {
        const std::vector<std::size_t> tool_calls =
            impl_->take_tool_calls(channel_index(delta.channel), delta.text.size());
        if (delta.channel == OutputChannel::Content) {
            impl_->saw_content |= !delta.text.empty();
            // The grammar opens a tool branch only with the `<tool_call>` token.
            if (impl_->combined && impl_->branch == ConstraintOutputBranch::Undecided &&
                !delta.text.empty())
                impl_->branch = !tool_calls.empty() && tool_calls.front() == 0
                                    ? ConstraintOutputBranch::Tools
                                    : ConstraintOutputBranch::Content;
            if (!impl_->combined || impl_->branch == ConstraintOutputBranch::Tools)
                delta.text = impl_->tool_call_output.feed({delta.text, tool_calls});
        } else if (impl_->collect_open_reasoning) {
            for (const std::size_t token : tool_calls) {
                impl_->open_reasoning_tool_calls.push_back(impl_->open_reasoning.size() + token);
            }
            impl_->open_reasoning.append(delta.text);
        }
    }
    // Content never follows a constrained call, so the calls' steps go after the text deltas (the
    // first take also carries a call an assistant prefix began).
    output.tool_calls() = impl_->tool_call_output.take_call_deltas();
    if (impl_->collect_open_reasoning && !impl_->state.in_reasoning) {
        impl_->collect_open_reasoning    = false;
        impl_->open_reasoning            = {};
        impl_->open_reasoning_tool_calls = {};
    }
    if (impl_->state.terminal &&
        (!impl_->combined || impl_->branch == ConstraintOutputBranch::Tools)) {
        // The reasoning channel is still open only when the model ended the turn without closing
        // its thinking.
        const fi::GeneratedText open_reasoning =
            impl_->state.in_reasoning
                ? fi::GeneratedText{impl_->open_reasoning, impl_->open_reasoning_tool_calls}
                : fi::GeneratedText{};
        fi::ToolCallOutputDecoder::Terminal terminal =
            impl_->tool_call_output.finish(impl_->preview_finish_reason, open_reasoning);
        // A call whose closing lines ended the output completes at the end: its last raw value
        // could have gone on until then.
        for (ToolCallDelta& delta : impl_->tool_call_output.take_call_deltas()) {
            output.tool_calls().push_back(std::move(delta));
        }
        impl_->tool_calls      = std::move(terminal.tool_calls);
        impl_->tool_call_parse = terminal.diagnostics;
        if (!terminal.content.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : output) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content != nullptr) {
                content->text += terminal.content;
            } else {
                output.push_back(OutputDelta{.channel = OutputChannel::Content,
                                             .text    = std::move(terminal.content)});
            }
        }
    }
    return output;
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

bool OutputSession::has_tool_calls() const noexcept {
    return impl_ != nullptr && !impl_->tool_calls.empty();
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->tool_call_parse : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

std::uint32_t OutputSession::canonical_reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.canonical_reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{
        .configured_budget     = impl_->semantic.budget,
        .model_thinking_tokens = impl_->semantic.model_thinking_tokens,
        .injected_tokens       = impl_->semantic.injected_tokens,
        .applied               = impl_->semantic.applied,
        .loop_detected         = impl_->semantic.loop_detected,
        .loop_thinking_tokens  = impl_->semantic.loop_thinking_tokens,
        .loop_coverage         = impl_->semantic.loop_coverage,
        .loop_run_on_chars     = impl_->semantic.loop_run_on_chars,
    };
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->state.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->state.matched_stop_order;
    if (index >= impl_->policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->policy.strings[index].text;
}

} // namespace infernix::models::qwen3_5
