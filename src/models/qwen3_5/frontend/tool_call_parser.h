#pragma once

#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"
#include "models/qwen3_5/frontend/tool_contract.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5::frontend {

// The call opener the model writes as its own added token.
inline constexpr std::string_view kToolCallOpen = "<tool_call>";

// Stands in the generated text for a `</think>` token that the answer does not show, where only the reader of the calls
// can tell what it is: inside a call's value the value quotes it, anywhere else it is stray framing. No text holds this
// byte (UTF-8, which the output session decodes to, never uses it). The reader takes it for white space between a call's
// tags, spells it inside a value, and publishes nothing for it anywhere else. To the Markdown code of the answer it is a
// character of text, as the token's bytes are to the constrained route's masks.
inline constexpr char kHiddenClose = '\xFE';

// Generated text and the byte offsets, ascending, at which the model's `<tool_call>` token starts
// in it. Only those openers start a call: the same spelling from ordinary text tokens is text.
struct GeneratedText {
    std::string_view text;
    std::span<const std::size_t> tool_call_tokens;
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

// The Markdown code state of answer text read so far, by CommonMark's code rules: a ``` or ~~~ fence,
// open from its opening line (up to three columns of indentation, a run of at least three, and no
// backtick in a backtick fence's info string) until a line of the same character, at least as long,
// with nothing after it; an indented code block (four or more columns, after a blank line, a heading
// or the start of the text); and a code span of the current paragraph, closed only by a backtick run
// of its opening length (a backslash outside a span makes the next backtick text). Block quotes (`>`,
// any depth) and list items (`-`, `+`, `*`, `1.`, `1)`) are containers, by CommonMark's rules for
// them: their lines' columns count from the container's content (a fence or indented code inside a
// quote or an item is code there), a line that does not repeat a quote's `>` or a list item's
// indentation ends it unless it continues a paragraph (laziness), and a fence ends with its container.
// Up to eight nested containers are read (consecutive quotes count as one); deeper ones are text. A
// tool-call marker inside code is a quoted example and stays text; a marker at the start of a line or
// of a container's content (after at most three columns of indentation) is outside any span opened on
// an earlier line, whose run may never close. The model's `<tool_call>` token straight after a fence run
// is no quote (quotes_token()). Only the text before a marker decides here, so streamed and whole outputs
// agree; what follows a call written inside a code span still open settles that call later (SpanCall). The
// state is fixed-size, so a copy costs nothing.
class MarkdownCodeTracker {
public:
    void feed(std::string_view text);
    // Whether the next byte lies inside a fence (its opening line included), an indented code block
    // or a code span.
    [[nodiscard]] bool in_code() const noexcept;
    // Whether the model's `<tool_call>` token at the next byte is quoted: in_code(), except straight after a
    // fence run, a line's content that is so far a run of three or more ``` or ~~~ that would open a fence, or
    // close the open one (its character, at least as long). The model writes its call there when it closes
    // its code on the call's line (a Qwen4-35B-A3B output closed a file it had shown that way), and a quoted
    // example puts the token on the next line or in a code span: the token opens a call there.
    [[nodiscard]] bool quotes_token() const noexcept;
    // Whether only a code span still open quotes that token (quotes_token() holds): no fence and no indented code.
    [[nodiscard]] bool token_in_open_span() const noexcept;
    // The model's token at the next byte opened a call straight after the text read, and reading resumes after
    // the call: a fence run right before it opens no fence, or closes the open one, and opens no code span.
    void enter_call() noexcept;

private:
    // Where the current line is: the open containers' prefixes (a quote's `>`, an item's indentation),
    // a possible list marker and the blanks after it, the indentation of its content, then outside a
    // fence an indented code line, the opening run of a possible fence (and its info string), the
    // hashes of a possible heading (and its text), or paragraph text; inside a fence a possible closing
    // run (and the blanks after it), or code.
    enum class Line : std::uint8_t {
        Prefix, Marker, Gap, Indent, Indented, Run, Info, Hashes, Heading, Text, Closer, CloserTail, Code
    };
    // An open container: `quotes` nested block quotes, or (`quotes` 0) a list item whose content starts
    // `offset` columns after its parent's.
    struct Container {
        std::uint32_t quotes = 0;
        std::uint32_t offset = 0;
    };
    static constexpr std::size_t kMaxContainers = 8;

    void byte(char c);
    // True when `c` was container syntax (a prefix, a marker or its blanks); otherwise the line takes it
    // as content.
    bool structure(char c);
    // The line's first content byte `c` does not repeat every open container.
    void begin_content(char c);
    bool open_quote();
    bool open_item(bool empty);
    void refute_marker();
    void close_containers();
    void next_container();
    void leaf(char c);
    [[nodiscard]] bool leaf_in_code() const noexcept;
    // The line's content so far is a fence run that ends here (quotes_token()).
    [[nodiscard]] bool after_fence_run() const noexcept;
    [[nodiscard]] std::uint32_t levels(std::size_t containers) const noexcept;
    [[nodiscard]] std::uint32_t indent() const noexcept { return column_ > base_ ? column_ - base_ : 0; }
    // A thematic break (`- - -`, `* * *`) is no list item: the line's content bytes are noted.
    void note(char c);
    void end_line();
    void text_byte(char c);
    // The open span once the backtick run in progress ends (0: none).
    [[nodiscard]] std::uint32_t open_span() const noexcept;

    std::array<Container, kMaxContainers> containers_{};
    std::uint8_t depth_         = 0;     // open containers
    char fence_                 = '\0';  // the open fence's character, '\0' when none is open
    std::uint32_t fence_run_    = 0;     // its opening run
    std::uint32_t fence_levels_ = 0;     // the container levels it is inside
    bool paragraph_             = false; // the last non-blank line was paragraph text (it takes no indented code)
    std::uint32_t span_         = 0;     // the paragraph's open code span: its backtick run (0: none)
    // The current line.
    Line line_                = Line::Indent;
    std::uint8_t entry_       = 0;     // the containers it repeats so far, and `level_` quotes of the next
    std::uint32_t level_      = 0;
    std::uint32_t column_     = 0;     // the next byte's column
    std::uint32_t base_       = 0;     // the column the innermost repeated container's content starts at
    bool marker_blank_        = false; // a `>` was read: one blank after it belongs to it
    bool lazy_pending_        = false; // a list marker decides whether the containers it did not repeat end
    char marker_              = '\0';  // the list marker read (Marker, Gap): its bullet, or '0' when ordered
    bool marker_done_         = false; // the marker is complete (an ordered one has its `.` or `)`)
    bool marker_one_          = false; // an ordered marker's number is 1
    std::uint8_t marker_digits_  = 0;
    std::uint32_t marker_column_ = 0;
    std::uint32_t marker_width_  = 0;
    std::uint8_t items_opened_   = 0;     // list items the line opened, and the paragraph state before them
    bool saved_paragraph_        = false;
    std::uint32_t saved_span_    = 0;
    char break_char_             = '\0';  // the content's character so far ('!': not a thematic break)
    std::uint32_t break_count_   = 0;
    char run_char_               = '\0';  // the character of the line's first run (Run, Info)
    std::uint32_t run_           = 0;     // the length of that run, or of the hashes, or of a closing run
    bool info_backtick_          = false; // a backtick in the info string (Info): no fence then
    std::uint32_t ticks_         = 0;     // the backtick run in progress
    bool escaped_                = false; // the previous byte was a backslash outside a span
};

// The calls the model wrote inside a code span that was still open (`` the stray ` here:<tool_call> ``), read as they
// go on. A backtick run that never closes is text (CommonMark), so such a call may be real; a quoted example is
// followed by the backticks that close its span. What follows tells them apart: the bytes from the `<tool_call>` token
// on are SpanCalls while they are calls in the model's own form (`<function=NAME>`, then its parameters, up to its
// `</tool_call>`; then white space, or the next call's token), and any other byte ends the reading: a quoted
// example. A backtick inside a value ends nothing (a shell command holds them), and neither does a call the value quotes
// (a token, then a function opener, up to its own `</tool_call>`, as the region parser reads it). It only watches: the
// bytes are text until the caller, at the end of the output or at a call that opens outside code, takes the calls
// instead. The grammar's companion (ToolCallRules) reads the answer's text with it too, so that the masks and the decoder
// find the same tokens to be text.
class SpanCalls {
public:
    // Whether the model's `<tool_call>` token at the next byte is text: `code`, the code state before it, quotes it, or
    // it stands in a value of a call read here (in_value()).
    [[nodiscard]] bool quotes_token(const MarkdownCodeTracker& code) const noexcept {
        return in_value() || code.quotes_token();
    }
    // That token is the next byte, and quotes_token(): it is a value's text, or the next call's after complete(), or it
    // begins the calls where only an open code span quotes it (then true), after `lead` bytes of white space, which a call
    // taken drops.
    bool read_token(const MarkdownCodeTracker& code, std::size_t lead) noexcept;
    // `token`: the model's `<tool_call>` token starts at `byte`.
    void step(char byte, bool token) noexcept;
    void clear() noexcept { *this = {}; }

    [[nodiscard]] bool active() const noexcept { return state_ != State::None; }
    // The bytes read are whole calls, then at most white space. After a call the value quotes, too, since that may have
    // been this call's own closer (a value quoting an opener alone): the region parser tells.
    [[nodiscard]] bool complete() const noexcept { return state_ == State::Closed || (inside() && quote_ended_); }
    // Past a call's `<function=NAME>` and the tag after it, before its `</tool_call>`.
    [[nodiscard]] bool inside() const noexcept { return state_ == State::Body; }
    // Inside a parameter's value, or between two parameters, of a call that begins as the model frames one: the function,
    // the first parameter and its value each on a line of their own. An example in an inline code span is not framed so,
    // and where it stops short of its `</tool_call>` it does not take the call after it for its value's text.
    [[nodiscard]] bool in_value() const noexcept;
    // The bytes read, the white space before the first token (lead()) included.
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t lead() const noexcept { return lead_; }

private:
    enum class State : std::uint8_t {
        None,
        Token,    // the `<tool_call>` token's own bytes
        Function, // white space, then `<function=`
        Name,     // NAME, up to its `>`
        Tag,      // white space, then `<parameter` or `</function>`
        Body,     // up to `</tool_call>`
        Closed,   // white space after it
    };
    // The first parameter's opener in the body: `=NAME`, the byte after its `>`, or past both.
    enum class Header : std::uint8_t { Name, End, Read };

    void open_next() noexcept;
    void quoted_opener(char byte, bool token) noexcept;

    State state_          = State::None;
    bool closing_         = false; // Tag: `</` was read; Body: the call has no parameters
    std::uint8_t matched_ = 0;     // bytes of the state's literal read
    bool framed_          = false; // the call's openers so far begin a line each (in_value())
    bool line_            = false; // the white space before the state's literal ends with a line break
    // The body.
    Header header_             = Header::Name;
    std::uint8_t last_tags_    = 0;     // bytes read of a `</parameter>` and `</function>` with white space between them
    std::uint8_t quote_skip_   = 0;     // bytes left of a `<tool_call>` token
    std::uint8_t quote_probe_  = 0;     // 1 + the bytes read of the function opener after that token (0: none awaited)
    bool quote_invoke_         = false; // that opener is `<invoke`
    bool quote_ended_          = false; // a quoted call's closer was the last text read
    std::uint32_t quoted_      = 0;     // the quoted calls open
    std::size_t lead_          = 0;
    std::size_t size_          = 0;
};

// The one reader of where a call opens in generated text: the model's `<tool_call>` token, unless it is quoted in
// Markdown code; on free output also the wrapper-less agent-harness openers spelled in the text (`<function=`,
// `<invoke `, `<function_calls>` and their variants), unless quoted in code or right after a `<tool_call>` that is text
// (spelled with ordinary tokens, or a quoted token), whose wrapper they belong to. Whitespace that may precede a
// marker is held, so it joins the region a marker opens; bytes that may begin a bare marker are held until the marker
// is complete or refuted. The streamed decoder, the whole-output parse with its retries and the recovery of calls
// from open thinking all read openers with it, so every reading opens a call at the same bytes.
class CallMarkers {
public:
    enum class Open : std::uint8_t {
        None,  // the byte is text, or held
        Token, // the model's token at this byte opens a call: the region is held(), then this byte onward
        Bare,  // the bare marker this byte completes opens a call: the region is held(), which ends with the marker
    };

    // `bare`: read the bare openers (free output). `quotes`: a marker inside Markdown code is text (an answer's; open
    // thinking is not read for code). `code`: the code state of the text before.
    explicit CallMarkers(bool bare = false, bool quotes = true, MarkdownCodeTracker code = {}) noexcept
        : code_(code), bare_(bare), quotes_(quotes) {}

    // The next byte; `token`: the model's `<tool_call>` token starts at it. Bytes it releases as text are appended
    // to `text` (when not null), in order.
    Open step(char byte, bool token, std::string* text);
    // The caller declines the call that just opened (a whole-output parse whose region did not parse): what was held
    // is text, then `token_bytes`, a declined token's own bytes, which the caller does not step again (a bare
    // marker's bytes are held already). Openers are then read with `bare`. A declined token is the model's, so the
    // bare marker right after it is not inside a text wrapper.
    void decline(bool bare, std::string_view token_bytes, std::string* text);

    // The held bytes: whitespace, then a possible (or, after Open::Bare, the complete) bare marker.
    [[nodiscard]] std::string_view held() const noexcept { return held_; }
    [[nodiscard]] std::string take_held() noexcept;
    // The held bytes that may begin a bare marker.
    [[nodiscard]] std::size_t held_marker() const noexcept { return marker_; }
    // The code state of the released text (held bytes excluded).
    [[nodiscard]] const MarkdownCodeTracker& code() const noexcept { return code_; }
    // After Open::Bare: the closer that ends the call its marker opened, as the region parser reads it
    // (`</function_calls>` after `<function_calls>`, `</invoke>` after an `<invoke` marker, `</function>` after a
    // `<function` one).
    [[nodiscard]] std::string_view bare_close() const noexcept;
    // The call that just opened is the caller's to read up to its closer, and reading resumes after it: the held
    // bytes are the call's, and its bytes are not stepped (a reader of stop strings, which match no call's bytes).
    // A token straight after a fence run (nothing held) took that run (MarkdownCodeTracker::enter_call).
    void enter_call() noexcept;

    // The calls inside an open code span that the bytes stepped so far end with. They stay complete() where step()
    // returns Open::Token: a call outside code follows them.
    [[nodiscard]] const SpanCalls& span_calls() const noexcept { return span_calls_; }
    // The code state before them (before their lead()).
    [[nodiscard]] const MarkdownCodeTracker& span_calls_code() const noexcept { return span_calls_code_; }
    // They are text: the caller no longer asks for them.
    void clear_span_calls() noexcept { span_calls_.clear(); }

private:
    void release(std::string_view bytes, std::string* text);
    void release_held(std::string* text);
    // The code state at the marker at the held bytes' end.
    [[nodiscard]] MarkdownCodeTracker code_before_marker() const;
    [[nodiscard]] bool after_text_wrapper() const noexcept;

    MarkdownCodeTracker code_;
    MarkdownCodeTracker span_calls_code_;
    SpanCalls span_calls_;
    std::string held_;
    std::size_t marker_ = 0;
    // The last released bytes, enough to see a `<tool_call>` that is text.
    std::array<char, 11> tail_{};
    std::uint8_t tail_size_ = 0;
    bool bare_              = false;
    bool quotes_            = true;
};

// Parse Qwen's XML-like tool-call format. In tolerant mode, a complete function call is
// recovered even when the model adds malformed wrapper markup, a trailing suffix, or stops at
// its output budget before the closing tags; the strict parser keeps its all-or-nothing
// behavior. A `<tool_call>` wrapper opens a call only where the model wrote its token. Free output
// also reads the wrapper-less agent-harness openers (`<function=...>`, `<invoke ...>`,
// `<function_calls>`), which have no token of their own, by their spelling; a marker inside
// Markdown code is text there, and `code` is the code state of the text before `output`. Calls the model wrote inside
// a code span still open (SpanCalls) are calls when they parse strictly and nothing but calls follows: the model
// ended its turn after them, or a call opened outside code.
// `cut_short`: the generation was cut short (output or context budget, cancellation) rather than
// ended by the model. Tolerant mode keeps a final call the end left inside its arguments only
// then; otherwise such a call is returned as text with a truncated-tail diagnostic.
[[nodiscard]] ParsedToolCallOutput
parse_qwen_tool_call_output(GeneratedText output, std::size_t max_tool_name_length,
                            const ToolCallOutputContract& contract, bool tolerant = false,
                            MarkdownCodeTracker code = {}, bool cut_short = false);

class ConstrainedToolStream;

// A function name's bytes: ASCII letters, digits, `_` and `-`.
[[nodiscard]] constexpr bool function_name_byte(char byte) noexcept {
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9') || byte == '_' ||
           byte == '-';
}

// Incrementally publishes bytes that are provably outside a possible terminal Qwen tool-call
// suffix. Constrained output streams its calls as they are generated (take_call_deltas) and at
// terminal time retains the completed ones across interruptions; free output publishes its calls at
// terminal time and restores malformed regions verbatim. On both routes calls inside an open code span
// wait for what follows them (SpanCalls): no grammar constrained them, so on the constrained route they
// are calls only where the contract asks for nothing a grammar has to enforce (span_calls_failure).
class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length, bool tolerant = false);
    ~ToolCallOutputDecoder();
    ToolCallOutputDecoder(ToolCallOutputDecoder&&) noexcept;
    ToolCallOutputDecoder& operator=(ToolCallOutputDecoder&&) noexcept;

    // Whether a grammar constrains the calls (the constrained tool route).
    [[nodiscard]] bool constrained() const noexcept { return contract_ && contract_->constrained; }
    [[nodiscard]] bool in_tool_region() const noexcept { return saw_tool_marker_ || markers_.held_marker() != 0; }
    // A reader of where calls open as this decoder reads them, from the start of the output.
    [[nodiscard]] CallMarkers call_markers() const noexcept {
        return CallMarkers(contract_ && !contract_->constrained);
    }
    // Feeds the next bytes of the generated content stream; `tool_call_tokens` are relative to
    // this piece. A token's bytes may continue in the next piece.
    [[nodiscard]] std::string feed(GeneratedText content);
    // The constrained calls' steps read since the last take, in generation order. A call whose
    // closing lines end the output completes in finish(), so take its last step after that.
    [[nodiscard]] std::vector<ToolCallDelta> take_call_deltas();
    // The assistant prefix a request continues is the client's text: each `<tool_call>` spelled
    // in it is the opener of the call it continues.
    void initialize_continuation(std::string_view prefix);
    // `open_reasoning` is the thinking of a turn that ended without closing it. For free tool
    // output in tolerant mode, when the turn ended on a stop token and no content was fed,
    // complete calls stranded at the end of that thinking become the structured turn.
    [[nodiscard]] Terminal finish(FinishReason reason          = FinishReason::StopToken,
                                  GeneratedText open_reasoning = {});

private:
    void append_region(GeneratedText content, std::size_t from);
    // Appends the bytes a step released to `visible`, but for those of calls inside an open code span, which wait in
    // span_text_; `token`: the step was at the model's `<tool_call>` token, quoted there.
    void publish(std::string_view released, bool token, std::string& visible);
    // A call opened outside code: the calls waiting in span_text_ right before it are calls too (they join its region,
    // or on the constrained route its stream), or they are text and join `visible`.
    void settle_span_calls(std::string& visible);

    std::shared_ptr<const ToolCallOutputContract> contract_;
    // The constrained route's calls, read as they arrive from the region's first token.
    std::unique_ptr<ConstrainedToolStream> stream_;
    // Where a call opens in the fed text (the bytes it holds publish as text or begin the region).
    CallMarkers markers_;
    // The text from the calls inside an open code span on (CallMarkers::span_calls), withheld until what follows
    // settles them, and the offsets in it at which a `<tool_call>` token starts.
    std::string span_text_;
    std::vector<std::size_t> span_tokens_;
    std::string tool_region_;
    // Offsets in tool_region_ at which a `<tool_call>` token starts.
    std::vector<std::size_t> region_tool_calls_;
    // The code state of the text before the tool region (the state its parse starts from).
    MarkdownCodeTracker region_code_;
    std::size_t max_tool_name_length_        = 0;
    bool tolerant_                           = false;
    bool saw_tool_marker_                    = false;
    bool fed_content_                        = false;
    bool finished_                           = false;
    std::size_t continuation_withheld_bytes_ = 0;
};

} // namespace infernix::models::qwen3_5::frontend
