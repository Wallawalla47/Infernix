#pragma once

// Mistral 5's reply, token by token: the reasoning and content channels and the tool calls of one turn
// (docs/maintainer/mistral5_nano-design.md §15, the reference's parser and Infernix's departures from it).
//
// Markers count by token identity: [THINK] opens reasoning anywhere in content, [/THINK] closes it (absorbed in
// content), [TOOL_CALLS] ends reasoning or content and opens a call, whose name runs to [ARGS] and whose arguments run
// to the next [TOOL_CALLS] or the turn's end; nothing returns to content after a call. Their spellings in ordinary
// tokens are text; every other special token is dropped. A call is published only when it is well formed: a declared
// name (or, for a client keeping its own tools, any it can send back) and arguments that are one JSON object, empty arguments
// meaning `{}`. A call that is not one is published as the turn's text, its markers' spellings included, with its
// reason in the diagnostics. Tolerant mode (`--tolerant-tool-calls`) also takes the reference's recoveries: a `{` ending
// the name, a missing [ARGS] (arguments `{}`), and the first JSON object of arguments followed by other text.
// Without callable tools, [TOOL_CALLS] and the rest of the turn are text.
//
// On the constrained route (ReplyRules::constrained) the turn's grammar writes every call whole and well formed, so a call
// is published while it is written: its name at [ARGS], then its arguments (models/json_argument_stream.h). It can no
// longer become text: one that a limit or a cancellation cuts is left out of the turn's calls and its text, and a stream
// keeps what it was sent.
//
// Whitespace (Python's str.isspace): reasoning's trailing whitespace is dropped at each block's end; content's
// trailing whitespace is held until more content comes, published at the turn's end, and dropped when a published
// call follows (so whitespace-only content before a call is dropped).
//
// The parser is a value: a round's preview steps a copy and commits it by assignment.

#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "models/json_argument_stream.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernix::models::mistral5 {

// What a generated token is to the reply.
enum class ReplyToken : std::uint8_t { Text, Think, ThinkEnd, ToolCalls, Args, Special };

struct ReplyRules {
    bool calls    = false;              // the turn has callable tools: [TOOL_CALLS] opens a call
    bool any_name = false;              // the client keeps its own tools: any name it can send back is one
    std::unordered_set<std::string> names; // the declared tools
    std::size_t name_max_length = 128;  // of an undeclared one (OutputOptions::tool_name_max_length)
    bool tolerant = false;              // --tolerant-tool-calls
    bool reasoning_opened = false;      // the prompt left [THINK] open: the turn starts in reasoning
    bool constrained = false;           // the turn's grammar writes the calls: they are published as they are written
    std::unordered_map<std::string, std::vector<std::string>> required; // of a declared tool, the properties its schema requires
};

// The reply's text in order; consecutive pieces of one channel join. A constrained call's steps follow the text: nothing
// returns to content after a call.
struct ReplyText {
    std::vector<OutputDelta> deltas;
    std::vector<ToolCallDelta> calls;
    void append(OutputChannel channel, std::string_view text);
};

class ReplyParser {
public:
    enum class Phase : std::uint8_t { Content, Reasoning, Name, Args, Text };

    explicit ReplyParser(std::shared_ptr<const ReplyRules> rules);

    // One generated token: its kind and bytes (a marker's are its spelling). Publishes what it settles into `out`.
    void step(ReplyToken kind, std::string_view bytes, ReplyText& out);
    // The turn's end: held text is published or dropped by its rule, and an open call closes (a call has no
    // terminator: the turn's end token ends it). `turn_ended` false: a limit or a cancellation cut the turn, so an open
    // call is text (MalformedStructure), as a call cut in the other families' sessions.
    // `cancelled`: half a call is not published at all, as nobody reads on.
    void finish(ReplyText& out, bool turn_ended = true, bool cancelled = false);

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] const std::vector<GeneratedToolCall>& calls() const noexcept { return calls_; }
    [[nodiscard]] std::vector<GeneratedToolCall> take_calls() noexcept { return std::move(calls_); }
    [[nodiscard]] const ToolCallParseDiagnostics& diagnostics() const noexcept { return diagnostics_; }
    // A constrained call ended before its arguments did. The turn's grammar refuses the token that did it; the parser reads
    // it first.
    [[nodiscard]] bool cut_short() const noexcept { return cut_short_; }

    // The open channel's trailing white space, read but not published yet (text() holds it: what follows decides).
    [[nodiscard]] std::string_view held() const noexcept {
        return phase_ == Phase::Reasoning ? reasoning_hold_ : phase_ == Phase::Content || phase_ == Phase::Text ? content_hold_ : std::string_view{};
    }

private:
    struct Call {
        std::string name;      // the name's bytes
        std::string arguments; // the arguments' bytes
        std::string text;      // everything the call wrote, markers' spellings included (its text when not a call)
        std::string before;    // content whitespace held when the call opened (published only if it is text)
        bool separator = false; // [ARGS] (or, tolerant, a `{`) ended the name
        bool brace     = false; // the separator was a `{` (a tolerant recovery)
        bool marker    = false; // a marker with no meaning inside a call
        bool whole = false;     // the constrained route's, read when it closes as on the others: its name cannot go out
        JsonArgumentStream stream; // the constrained route's: `arguments` is what it published
    };
    // Whether the open call goes out as it is written.
    [[nodiscard]] bool streams() const noexcept { return rules_->constrained && !call_.whole; }

    void text(OutputChannel channel, std::string_view bytes, ReplyText& out);
    void close_text(ReplyText& out);
    void end_reasoning(ReplyText& out);
    void open_call(std::string_view spelling, ReplyText& out);
    void step_constrained_call(ReplyToken kind, std::string_view bytes, ReplyText& out);
    void close_constrained_call(ReplyText& out);
    [[nodiscard]] ToolCallDelta& call_step(ReplyText& out) const;
    void close_call(ReplyText& out);
    void publish_call(std::string name, std::string arguments);
    void fall_back(Call call, ToolCallParseFallbackReason reason, ReplyText& out);

    std::shared_ptr<const ReplyRules> rules_;
    Phase phase_ = Phase::Content;
    std::string utf8_;          // an incomplete code point of the open text
    std::string reasoning_hold_; // reasoning's trailing whitespace
    std::string content_hold_;   // content's trailing whitespace
    Call call_;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
    bool cut_short_ = false;
};

// Python's str.strip() on UTF-8 text (str.isspace's characters); the text must be valid UTF-8.
[[nodiscard]] std::string_view python_strip(std::string_view text) noexcept;

// The byte length of the first JSON value of `text` when it opens with `{` or `[` and its brackets close (by their
// syntax outside strings alone; the caller checks the value), else 0.
[[nodiscard]] std::size_t first_bracketed_value(std::string_view text) noexcept;

} // namespace infernix::models::mistral5
