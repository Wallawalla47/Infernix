#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace infernix::models::qwen3_5::frontend {

// The canonical framing of a constrained tool call, as the constrained route's masks admit it (tool_call_rules.cpp):
// `<tool_call>` (the model's token) `\n<function=NAME>\n`, then `<parameter=NAME>\nVALUE\n</parameter>\n` per
// parameter, then `</function>\n</tool_call>`, and `\n` before the next call's token. A template that joins calls
// directly (Qwen4's: CompiledChatTemplate::calls_joined, CallFraming's `joined`) writes the next call's token right
// after `</tool_call>`; its framing reads the token there as well as after the `\n`.
inline constexpr std::string_view kCallFirstOpener = "<tool_call>\n<function=";
inline constexpr std::string_view kCallNextOpener  = "\n<tool_call>\n<function=";
inline constexpr std::string_view kFunctionOpen    = "\n<function=";
inline constexpr std::string_view kParameterOpen   = "<parameter=";
// A raw value's terminator; a JSON value ends at its line's `\n`, then this closes it.
inline constexpr std::string_view kValueEnd     = "\n</parameter>";
inline constexpr std::string_view kJsonValueEnd = "</parameter>\n";
inline constexpr std::string_view kCallClose    = "</function>\n</tool_call>";
// A raw value's terminator and the whole call's closing lines: value text when more text follows.
inline constexpr std::string_view kQuotedClose = "\n</parameter>\n</function>\n</tool_call>";

// The next call's opening line in ordinary bytes, which the text after a raw value's quoted closing lines may not
// begin with when the reader says so (the constrained route opens the next call there only with the model's token).
inline constexpr std::string_view kSpelledOpener = kCallNextOpener.substr(0, 12);
// A call quoted inside a free-text value: the model's `<tool_call>` token and a function opener open it; inside it a
// parameter opener opens one of its parameters, an inline parameter closer closes it, and a call closer that is not
// part of its closing lines ends it.
inline constexpr std::string_view kQuoteOpen      = kCallFirstOpener;
inline constexpr std::string_view kParameterClose = "</parameter>";
inline constexpr std::string_view kToolClose      = "</tool_call>";

static_assert(kCallFirstOpener.substr(std::string_view("<tool_call>").size()) == kFunctionOpen);
static_assert(kCallNextOpener.substr(1) == kCallFirstOpener);
static_assert(kQuotedClose.substr(0, kValueEnd.size()) == kValueEnd &&
              kQuotedClose.substr(kValueEnd.size(), 1) == std::string_view("\n") &&
              kQuotedClose.substr(kValueEnd.size() + 1) == kCallClose);
static_assert(kSpelledOpener == std::string_view("\n<tool_call>"));

// UTF-8 read one byte at a time, as xgrammar's string text is: Unicode scalar values, without overlong forms, surrogates
// or code points past U+10FFFF. A state says what the next byte may be: kUtf8Boundary between characters, 1-3 more
// continuation bytes, or the restricted first continuation after E0, ED, F0 and F4 (then 1 or 2 more).
inline constexpr std::uint8_t kUtf8Boundary = 0;
inline constexpr std::uint8_t kUtf8States   = 8;
inline constexpr std::uint8_t kUtf8Invalid  = 0xFF;

[[nodiscard]] constexpr std::uint8_t utf8_next(std::uint8_t state, unsigned char byte) noexcept {
    switch (state) {
    case 0:
        if (byte < 0x80U) { return 0; }
        if (byte >= 0xC2U && byte <= 0xDFU) { return 1; }
        if (byte == 0xE0U) { return 4; }
        if (byte == 0xEDU) { return 5; }
        if (byte >= 0xE1U && byte <= 0xEFU) { return 2; }
        if (byte == 0xF0U) { return 6; }
        if (byte >= 0xF1U && byte <= 0xF3U) { return 3; }
        if (byte == 0xF4U) { return 7; }
        return kUtf8Invalid;
    case 1:
    case 2:
    case 3: return (byte & 0xC0U) == 0x80U ? static_cast<std::uint8_t>(state - 1) : kUtf8Invalid;
    case 4: return byte >= 0xA0U && byte <= 0xBFU ? 1 : kUtf8Invalid;
    case 5: return byte >= 0x80U && byte <= 0x9FU ? 1 : kUtf8Invalid;
    case 6: return byte >= 0x90U && byte <= 0xBFU ? 2 : kUtf8Invalid;
    case 7: return byte >= 0x80U && byte <= 0x8FU ? 2 : kUtf8Invalid;
    default: return kUtf8Invalid;
    }
}

// The state after `bytes` from `state` (kUtf8Invalid once one breaks the encoding; a character may stay partial).
[[nodiscard]] constexpr std::uint8_t utf8_after(std::uint8_t state, std::string_view bytes) noexcept {
    for (const char byte : bytes) {
        state = utf8_next(state, static_cast<unsigned char>(byte));
        if (state == kUtf8Invalid) { break; }
    }
    return state;
}

// The one reader of that framing, shared by the constrained route's decoder (ConstrainedToolStream, which publishes
// the calls as they are committed) and its grammar companion (ToolCallRules, which reads accepted and lookahead
// tokens, copies the state for each lookahead and rolls back to a committed copy). A value type: copying it is the
// companion's lookahead.
//
// A raw value ends at its first `\n</parameter>` (`\n` occurs in the terminator only at its start), unless it
// begins the whole call's closing lines that more text follows: the next byte after them decides (the next call's
// token, after their `\n`, or the end of the output closes the call; other text continues the value, as in a document
// that quotes them). A framing that is `joined` (a template that joins calls directly) also reads the next call's
// token right after the closing lines, with no `\n`. When the call names only its declared parameters, a raw value's
// `\n</parameter>\n<parameter=NAME>` opens NAME only when the reader takes it; otherwise the whole line is the
// value's text. A JSON value is delimited lexically: a `\n` outside its strings at depth 0 ends it.
//
// A free-text value may quote calls (a file or an edit documenting the call format): the model's `<tool_call>` token
// and `\n<function=` open a quoted call, which is the value's text up to its closing lines, or up to a `</tool_call>`
// that is not part of them (a quoted call without parameters). Inside it, a `<parameter=` opens a quoted parameter and
// an inline `</parameter>` closes it. While a quoted parameter is open, `\n</parameter>` is the quoted call's: what
// follows it is its text (another quoted parameter line, its closing lines, anything else), except a parameter line
// whose NAME the reader takes, which ends the value and opens NAME as the framing's own line would (a snippet that
// ends inside a quoted parameter, then the call's next parameter). Without one (a snippet that opened no quoted
// parameter), `\n</parameter>` ends the value as before. The quoted call's whole closing lines wait for the next byte
// like the call's own: the end of the output written by the model closes the call there, an output cut there leaves
// it open (it is not known to be complete), and `\n` with the model's token (or the token alone when `joined`) opens
// another quoted call in the value.
//
// What the framing does not decide, the reader does through its sink:
//   bool next_call()                     another call may follow a completed one (parallel calls)
//   bool name(bool function, const std::string& prefix)
//                                        after each byte of a function name, or of a parameter name off a deferred
//                                        line: a name the reader takes may begin with PREFIX
//   bool function(std::string& name)     the call names function NAME; false: not a call the reader takes
//   bool defers()                        the call's parameter line after a raw value waits for its NAME
//   bool takes(const std::string& name)  that deferred line's NAME opens the next parameter (else it is text)
//   bool line_text(const std::string& name)
//                                        a deferred line whose NAME was not taken is the value's text
//   bool may_open()                      the call may name another parameter (its `<p`, off a deferred line)
//   bool may_close()                     the call may close: its `</` (unless closing lines that may continue its
//                                        last value follow), and the closing lines' decision by the next call's token
//   bool parameter(std::string& name)    the next parameter is NAME; false: not one the reader takes
//   bool json_value()                    the parameter's value is JSON rather than raw text
//   bool continues()                     the raw value may go on after the whole call's closing lines
//   bool quotes()                        the raw value is free text, which may quote calls
//   bool utf8()                          raw values and parameter names are UTF-8 text (else any bytes)
//   bool opener_bytes()                  the next call's `<tool_call>` may be ordinary bytes, not the model's token
//   bool spelled_opener()                the text after quoted closing lines may begin with kSpelledOpener's bytes
//   void value_text(std::string_view)    a raw value's bytes, in order
//   void json_text(char)                 a JSON value's byte
//   void json_depth(int)                 a JSON value's nesting after its `{` or `[`
//   bool json_end()                      the JSON value ended; false: it is not one
//   void value_end(bool last)            a raw value ended; `last`: the call's closing lines follow it
//   void call_end()                      the call is complete
// The decoder answers every question but the names its contract decides with what it reads anyway (any name until its
// `>`, any bytes); the grammar's companion answers them with the constrained route's rules, so its masks hold those
// rules on names, required parameters, UTF-8 and the next call's token.
// NAME arguments are the framing's buffer, which the sink may move from: the framing clears it before reading the
// next name.
class CallFraming {
public:
    enum class Phase : std::uint8_t {
        Opener,       // a call's opener; after a call, the join first (or its closing lines' decision)
        FunctionName,
        FunctionEnd,  // the `\n` after the name's `>`
        Parameters,   // `<`, then `p` opens a parameter and `/` closes the call
        ParameterOpen,
        CallClose,
        ParameterName,
        ValueStart,   // the `\n` after the name's `>`
        Value,
        ValueClose,   // what follows the value's terminator
        Invalid,      // not the canonical framing (or a name the reader refused)
    };

    // What decides how the framing reads any bytes, apart from the name being read (only the reader's decisions read
    // it): the grammar companion's token table (CallFramingTable) is keyed by it.
    struct Key {
        Phase phase           = Phase::Opener;
        std::uint32_t matched = 0;
        std::uint32_t held    = 0;
        bool called           = false;
        bool closing          = false;
        bool deferred         = false;
        bool json             = false;
        bool quoted           = false;
        bool escaped          = false;
        int depth             = 0;
        std::uint8_t utf8     = kUtf8Boundary; // a raw value's or parameter name's UTF-8 state
        std::uint8_t spelled  = 0;             // kSpelledOpener's bytes begun after quoted closing lines (0: none)
        // A call quoted inside the value (see the class comment): its opener's bytes matched so far, whether one is
        // open and has an open parameter, and its parameter opener's, inline closer's and `</tool_call>`'s bytes.
        std::uint8_t opener          = 0;
        bool quote                   = false;
        bool quoted_parameter        = false;
        std::uint8_t parameter_tag   = 0;
        std::uint8_t parameter_close = 0;
        std::uint8_t tool_close      = 0;
        bool joined                  = false; // the next call's token may follow a call with no `\n` (Qwen4's join)

        friend bool operator==(const Key&, const Key&) = default;
    };

    CallFraming() noexcept = default;
    // `joined`: the chat template joins calls with no `\n` between them (CompiledChatTemplate::calls_joined), so the
    // next call's token may also follow a call directly.
    explicit CallFraming(bool joined) noexcept : joined_(joined) {}

    [[nodiscard]] Key key() const noexcept {
        return {phase_,   matched_, held_,  called_, closing_, deferred_,        json_,          quoted_,
                escaped_, depth_,   utf8_,  spelled_, opener_, quote_,           quoted_parameter_, parameter_tag_,
                parameter_close_, tool_close_, joined_};
    }

    // A framing in the state `key` names, before any name byte.
    [[nodiscard]] static CallFraming at(const Key& key) noexcept {
        CallFraming framing(key.joined);
        framing.phase_    = key.phase;
        framing.matched_  = key.matched;
        framing.held_     = key.held;
        framing.called_   = key.called;
        framing.closing_  = key.closing;
        framing.deferred_ = key.deferred;
        framing.json_     = key.json;
        framing.quoted_   = key.quoted;
        framing.escaped_  = key.escaped;
        framing.depth_    = key.depth;
        framing.utf8_     = key.utf8;
        framing.spelled_  = key.spelled;
        framing.opener_           = key.opener;
        framing.quote_            = key.quote;
        framing.quoted_parameter_ = key.quoted_parameter;
        framing.parameter_tag_    = key.parameter_tag;
        framing.parameter_close_  = key.parameter_close;
        framing.tool_close_       = key.tool_close;
        return framing;
    }

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    // The function or parameter name read so far (in a name's phase).
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    // Whether the parameter line being read follows a raw value's terminator and waits for its name.
    [[nodiscard]] bool deferred() const noexcept { return deferred_; }
    [[nodiscard]] bool invalid() const noexcept { return phase_ == Phase::Invalid; }
    // Bytes of the current literal matched (the `<` of a parameter or close, the `\n` after a call).
    [[nodiscard]] std::size_t matched() const noexcept { return matched_; }
    [[nodiscard]] bool joined() const noexcept { return joined_; }
    // Whether a call's closing lines were read and the next byte decides what they are.
    [[nodiscard]] bool closing() const noexcept { return closing_ && phase_ == Phase::Opener; }
    // Whether those closing lines end a call quoted in the value: the model's token after their `\n` opens another
    // quoted call, not the next call.
    [[nodiscard]] bool quote_closing() const noexcept { return closing() && quote_; }
    // Whether the call may be over with no more of its value: its closing lines were read and wait for their decision,
    // unless they end a quoted call and their `\n` was read (only the value's text or another quoted call follows).
    [[nodiscard]] bool may_complete() const noexcept { return closing() && !(quote_ && matched_ != 0); }
    // Between calls: no call open, none partly read, and no closing lines waiting for their decision.
    [[nodiscard]] bool between_calls() const noexcept { return phase_ == Phase::Opener && matched_ == 0 && !closing_; }
    // Whether a call's closing lines were read (its own, or the closing lines still waiting for their decision).
    [[nodiscard]] bool after_call() const noexcept { return phase_ == Phase::Opener && (called_ || closing_); }
    // Whether the model's `<tool_call>` token, read now, opens the next call (after a call and its `\n`, or right after
    // the call when `joined`).
    [[nodiscard]] bool opens_next(bool parallel) const noexcept {
        return parallel && after_call() && (matched_ == 1 || (joined_ && matched_ == 0));
    }
    // Whether the next byte may complete a parameter name (a reader's name rules then decide).
    [[nodiscard]] bool naming() const noexcept {
        return phase_ == Phase::ParameterName || phase_ == Phase::ParameterOpen ||
               (phase_ == Phase::Parameters && matched_ != 0);
    }

    // The next byte; `token`: the model's `<tool_call>` token starts at it.
    template <class Sink> void step(char byte, bool token, Sink& sink) {
        switch (phase_) {
        case Phase::Opener:
            if (closing_) {
                // After the closing lines: `\n` and the next call's token close the call (the token alone too when
                // `joined`); other text continues its last value.
                if (matched_ == 0 && byte == '\n') {
                    // The `\n` leads on only to the next call's token or to more of a value the lines may continue.
                    if (!sink.continues() && !sink.next_call()) {
                        phase_ = Phase::Invalid;
                        return;
                    }
                    matched_ = 1;
                    return;
                }
                if (matched_ == 0 && token && !joined_) { // no value holds the token, and no call follows without `\n`
                    phase_ = Phase::Invalid;
                    return;
                }
                if (!token) {
                    if (sink.continues()) {
                        continue_value(byte, sink);
                    } else {
                        phase_ = Phase::Invalid;
                    }
                    return;
                }
                if (quote_) { // a quoted call's closing lines: the token opens another quoted call
                    continue_quote(sink);
                    return;
                }
                if (!sink.may_close()) {
                    phase_ = Phase::Invalid;
                    return;
                }
                closing_ = false;
                sink.value_end(true);
                end_call(sink); // the `\n` already matched the next opener's (or the token stands for it below)
            }
            if (called_ && !sink.next_call()) {
                phase_ = Phase::Invalid;
                return;
            }
            // A template that joins calls directly writes the next call's token with no `\n` before it: the token
            // stands where the `\n` would.
            if (called_ && joined_ && matched_ == 0 && token) { matched_ = 1; }
            {
                const std::string_view opener = called_ ? kCallNextOpener : kCallFirstOpener;
                // The opener's `<tool_call>` is the model's token, unless the reader reads its bytes as the call too.
                if (matched_ == opener.find('<') && !token && !sink.opener_bytes()) {
                    phase_ = Phase::Invalid;
                } else if (match(opener, byte)) {
                    phase_ = Phase::FunctionName;
                    name_.clear();
                }
            }
            return;
        case Phase::FunctionName:
            if (byte != '>') {
                name_.push_back(byte);
                if (!sink.name(true, name_)) { phase_ = Phase::Invalid; }
            } else {
                phase_ = sink.function(name_) ? Phase::FunctionEnd : Phase::Invalid;
            }
            return;
        case Phase::FunctionEnd:
        case Phase::ValueStart:
            if (byte != '\n') {
                phase_ = Phase::Invalid;
            } else if (phase_ == Phase::FunctionEnd) {
                phase_ = Phase::Parameters;
            } else {
                json_    = sink.json_value();
                held_    = 0;
                quoted_  = false;
                escaped_ = false;
                depth_   = 0;
                utf8_    = kUtf8Boundary;
                spelled_ = 0;
                opener_  = 0;
                end_quote();
                phase_ = Phase::Value;
            }
            return;
        case Phase::Parameters:
            if (matched_ == 0) {
                if (byte == '<') {
                    matched_ = 1;
                } else if (quote_) {
                    release_quote(byte, sink);
                } else {
                    phase_ = Phase::Invalid;
                }
            } else if (byte == kParameterOpen[1]) {
                // Another parameter: the raw value ended, unless the call's parameter line waits for its name (always
                // after a quoted parameter's closer: the name decides whether the line is the quoted call's).
                if (closing_ && (quote_ || sink.defers())) {
                    deferred_ = true;
                } else {
                    if (!sink.may_open()) {
                        phase_ = Phase::Invalid;
                        return;
                    }
                    if (closing_) {
                        closing_ = false;
                        sink.value_end(false);
                    }
                }
                phase_   = Phase::ParameterOpen;
                matched_ = 2;
            } else if (byte == kCallClose[1]) {
                // The call closes here, unless these are closing lines that may continue its last value (then their
                // decision comes after them).
                if ((!closing_ || !sink.continues()) && !sink.may_close()) {
                    phase_ = Phase::Invalid;
                    return;
                }
                phase_   = Phase::CallClose;
                matched_ = 2;
            } else if (quote_) {
                release_quote(byte, sink);
            } else {
                phase_ = Phase::Invalid;
            }
            return;
        case Phase::ParameterOpen:
            if (quote_ && byte != kParameterOpen[matched_]) {
                release_quote(byte, sink);
            } else if (match(kParameterOpen, byte)) {
                phase_ = Phase::ParameterName;
                name_.clear();
                utf8_ = kUtf8Boundary;
            }
            return;
        case Phase::CallClose:
            if (quote_ && byte != kCallClose[matched_]) {
                release_quote(byte, sink);
            } else if (match(kCallClose, byte)) {
                if (closing_) {
                    phase_ = Phase::Opener; // the next byte decides
                } else {
                    end_call(sink);
                }
            }
            return;
        case Phase::ParameterName:
            if (byte == '>') {
                if (utf8_ != kUtf8Boundary) { // a name ends between characters
                    phase_ = Phase::Invalid;
                    return;
                }
                name_parameter(sink);
            } else if (byte == '<' || byte == '\r' || byte == '\n') {
                if (quote_) {
                    release_quote(byte, sink); // not a quoted parameter line: the quoted call's text
                } else {
                    phase_ = Phase::Invalid;
                }
            } else if (!text_byte(byte, sink)) {
                phase_ = Phase::Invalid;
            } else {
                name_.push_back(byte);
                if (!deferred_ && !sink.name(false, name_)) { phase_ = Phase::Invalid; }
            }
            return;
        case Phase::Value:
            if (json_) {
                json_byte(byte, sink);
            } else {
                raw_text_byte(byte, token, sink);
            }
            return;
        case Phase::ValueClose:
            if (quote_ && byte != '\n') {
                release_quote(byte, sink);
            } else if (match(json_ ? kJsonValueEnd : std::string_view("\n"), byte)) {
                phase_ = Phase::Parameters;
            }
            return;
        case Phase::Invalid: return;
        }
    }

    // The end of the output: closing lines still waiting close their call, unless they end a quoted call and the output
    // was `interrupted` (cut by its limit, the context or a cancellation): the call may have gone on.
    template <class Sink> void end(Sink& sink, bool interrupted) {
        if (closing() && !(quote_ && interrupted)) {
            closing_ = false;
            sink.value_end(true);
            end_call(sink);
        }
    }

private:
    // Matches the next byte of `text`; true once all of it has matched.
    bool match(std::string_view text, char byte) {
        if (byte != text[matched_]) {
            phase_ = Phase::Invalid;
            return false;
        }
        if (++matched_ != text.size()) { return false; }
        matched_ = 0;
        return true;
    }

    template <class Sink> void end_call(Sink& sink) {
        called_ = true;
        phase_  = Phase::Opener;
        sink.call_end();
    }

    // A parameter name's `>`. After a raw value's terminator in a call that names only its declared parameters, or
    // after a quoted parameter's closer, a name the reader takes opens that parameter; any other makes the whole line
    // the value's text (in a quoted call, the quoted call's next parameter).
    template <class Sink> void name_parameter(Sink& sink) {
        if (deferred_) {
            deferred_ = false;
            if (!sink.takes(name_)) {
                if (!quote_ && !sink.line_text(name_)) {
                    phase_ = Phase::Invalid;
                    return;
                }
                closing_ = false;
                held_    = 0;
                matched_ = 0;
                sink.value_text(kValueEnd);
                sink.value_text("\n");
                sink.value_text(kParameterOpen);
                sink.value_text(name_);
                sink.value_text(">");
                phase_ = Phase::Value;
                if (quote_) {
                    clear_quote_tags();
                    quoted_parameter_ = true;
                }
                return;
            }
            closing_ = false;
            end_quote(); // a snippet that ended inside a quoted parameter: the line is the call's own
            sink.value_end(false);
        }
        phase_ = sink.parameter(name_) ? Phase::ValueStart : Phase::Invalid;
    }

    // A byte of a raw value or a parameter name: false when it breaks UTF-8 text the reader requires.
    template <class Sink> bool text_byte(char byte, Sink& sink) {
        if (!sink.utf8()) { return true; }
        utf8_ = utf8_next(utf8_, static_cast<unsigned char>(byte));
        return utf8_ != kUtf8Invalid;
    }

    // A raw value's byte as the reader checks it (UTF-8, and the next call's opening line spelled at the start of the
    // text after quoted closing lines), then read; `token`: the model's `<tool_call>` token starts at it.
    template <class Sink> void raw_text_byte(char byte, bool token, Sink& sink) {
        if (!text_byte(byte, sink)) {
            phase_ = Phase::Invalid;
            return;
        }
        if (spelled_ != 0) {
            if (byte != kSpelledOpener[spelled_]) {
                spelled_ = 0;
            } else if (++spelled_ == kSpelledOpener.size()) {
                spelled_ = 0;
                if (!sink.spelled_opener()) {
                    phase_ = Phase::Invalid;
                    return;
                }
            }
        }
        if (quote_) {
            quoted_byte(byte, sink);
            return;
        }
        raw_byte(byte, sink);
        if (phase_ != Phase::Value) {
            opener_ = 0;
            return;
        }
        // A quoted call opens at the model's token and the function opener after it.
        if (token) {
            opener_ = 1;
        } else if (opener_ != 0 && byte == kQuoteOpen[opener_]) {
            if (++opener_ == kQuoteOpen.size()) {
                opener_ = 0;
                if (sink.quotes()) { quote_ = true; }
            }
        } else {
            opener_ = 0;
        }
    }

    // A byte of a quoted call: its value's text, except a `\n</parameter>` (held like the value's terminator), which
    // is the quoted call's while it has an open parameter and the value's own terminator otherwise.
    template <class Sink> void quoted_byte(char byte, Sink& sink) {
        raw_byte(byte, sink);
        if (phase_ != Phase::Value) {
            if (!quoted_parameter_) { end_quote(); }
            clear_quote_tags();
            return;
        }
        if (advance(parameter_tag_, kParameterOpen, byte)) { quoted_parameter_ = true; }
        if (advance(parameter_close_, kParameterClose, byte)) { quoted_parameter_ = false; }
        if (advance(tool_close_, kToolClose, byte)) { end_quote(); }
    }

    // The next byte of a literal that begins with its only `<`: true once all of it has matched.
    static bool advance(std::uint8_t& matched, std::string_view literal, char byte) noexcept {
        if (byte == literal[matched]) {
            if (++matched != literal.size()) { return false; }
            matched = 0;
            return true;
        }
        matched = byte == '<' ? 1 : 0;
        return false;
    }

    void clear_quote_tags() noexcept {
        parameter_tag_   = 0;
        parameter_close_ = 0;
        tool_close_      = 0;
    }

    void end_quote() noexcept {
        quote_            = false;
        quoted_parameter_ = false;
        clear_quote_tags();
    }

    // What follows a quoted parameter's closer is not a parameter line or closing lines: the bytes held since the
    // closer are the quoted call's text (its parameter closed), and `byte` goes on as the value's.
    template <class Sink> void release_quote(char byte, Sink& sink) {
        sink.value_text(kValueEnd);
        bool parameter_line = false;
        switch (phase_) {
        case Phase::Parameters:
            sink.value_text("\n");
            if (matched_ != 0) { sink.value_text("<"); }
            break;
        case Phase::CallClose:
            sink.value_text("\n");
            sink.value_text(kCallClose.substr(0, matched_));
            break;
        case Phase::ParameterOpen:
            sink.value_text("\n");
            sink.value_text(kParameterOpen.substr(0, matched_));
            break;
        case Phase::ParameterName:
            sink.value_text("\n");
            sink.value_text(kParameterOpen);
            sink.value_text(name_);
            parameter_line = true;
            break;
        default: break;
        }
        closing_  = false;
        deferred_ = false;
        matched_  = 0;
        held_     = 0;
        phase_    = Phase::Value;
        clear_quote_tags();
        quoted_parameter_ = parameter_line;
        raw_text_byte(byte, false, sink);
    }

    // A raw value's byte: held while it may begin the terminator.
    template <class Sink> void raw_byte(char byte, Sink& sink) {
        if (byte == kValueEnd[held_]) {
            if (++held_ == kValueEnd.size()) {
                held_    = 0;
                closing_ = true;
                phase_   = Phase::ValueClose;
            }
            return;
        }
        if (held_ != 0) {
            sink.value_text(kValueEnd.substr(0, held_));
            held_ = 0;
        }
        if (byte == kValueEnd[0]) {
            held_ = 1;
        } else {
            sink.value_text(std::string_view(&byte, 1));
        }
    }

    template <class Sink> void json_byte(char byte, Sink& sink) {
        if (quoted_) {
            if (escaped_) {
                escaped_ = false;
            } else if (byte == '\\') {
                escaped_ = true;
            } else if (byte == '"') {
                quoted_ = false;
            }
        } else if (byte == '"') {
            quoted_ = true;
        } else if (byte == '{' || byte == '[') {
            sink.json_depth(++depth_);
        } else if (byte == '}' || byte == ']') {
            if (--depth_ < 0) {
                phase_ = Phase::Invalid;
                return;
            }
        } else if (byte == '\n' && depth_ == 0) {
            phase_ = sink.json_end() ? Phase::ValueClose : Phase::Invalid;
            return;
        }
        sink.json_text(byte);
    }

    // The closing lines read since the raw value's terminator are its text, and `byte` (after the `\n` the next
    // opener would have begun with, when one was read) continues it.
    template <class Sink> void continue_value(char byte, Sink& sink) {
        const bool newline = matched_ != 0;
        closing_           = false;
        matched_           = 0;
        held_              = 0;
        spelled_           = 0;
        opener_            = 0;
        phase_             = Phase::Value;
        end_quote();
        sink.value_text(kQuotedClose);
        if (newline) {
            raw_text_byte('\n', false, sink);
            spelled_ = 1; // the text begins with kSpelledOpener's `\n`
        } else if (joined_) {
            spelled_ = 1; // a joined template's next opener has no `\n`: the text begins where its `<tool_call>` would
        }
        raw_text_byte(byte, false, sink);
    }

    // A quoted call's closing lines and their `\n` (when one was read: a `joined` framing reads the token without it)
    // are the value's text, and the model's token after them (its first byte, now) opens another quoted call.
    template <class Sink> void continue_quote(Sink& sink) {
        const bool newline = matched_ != 0;
        closing_           = false;
        matched_           = 0;
        held_              = 0;
        spelled_           = 0;
        opener_            = 0;
        phase_             = Phase::Value;
        end_quote();
        sink.value_text(kQuotedClose);
        if (newline) { raw_text_byte('\n', false, sink); }
        raw_text_byte('<', true, sink);
    }

    Phase phase_          = Phase::Opener;
    std::uint32_t matched_ = 0;
    std::uint32_t held_    = 0;     // a raw value's bytes matching its terminator so far
    bool called_           = false; // a call completed: the next opener begins with `\n`
    bool closing_          = false; // a raw value's terminator was read; the framing after it decides
    bool deferred_         = false; // a parameter line after a raw value's terminator: its name decides
    bool json_             = false; // the value is JSON
    bool quoted_           = false;
    bool escaped_          = false;
    int depth_             = 0;
    std::uint8_t utf8_     = kUtf8Boundary; // a raw value's or parameter name's UTF-8 state (utf8())
    std::uint8_t spelled_  = 0;             // kSpelledOpener's bytes matched at the start of the text after quoted
                                            // closing lines (0: no longer its start)
    // A call quoted inside a free-text value (the class comment).
    std::uint8_t opener_          = 0;     // kQuoteOpen's bytes matched, from the model's token on
    bool quote_                   = false; // a quoted call is open (also on its parameter's closer and closing lines)
    bool quoted_parameter_        = false; // it has an open parameter
    std::uint8_t parameter_tag_   = 0;     // kParameterOpen's bytes matched in it
    std::uint8_t parameter_close_ = 0;     // kParameterClose's bytes matched in it
    std::uint8_t tool_close_      = 0;     // kToolClose's bytes matched in it
    bool joined_                  = false; // the next call's token may follow a call with no `\n` (Qwen4's join)
    std::string name_;                      // the function or parameter name being read
};

// The decisions on a call's parameter names, taken alike by the constrained route's decoder (ConstrainedToolStream)
// and the grammar's companion (ToolCallRules), each over its own record of the names given (`given(name)`: the call
// named it before). `index`: the declaration index of the tool's parameter of that name, -1 when it declares none.
//
// The next parameter NAME: not empty and not given before; for a strict tool one it declares, after the previous one
// (`previous`, which it then becomes).
template <class Given>
[[nodiscard]] bool admits_parameter(bool strict, std::ptrdiff_t index, const Given& given, const std::string& name,
                                    std::ptrdiff_t& previous) {
    if (name.empty() || given(name)) { return false; }
    if (strict) {
        if (index < 0 || index <= previous) { return false; }
        previous = index;
    }
    return true;
}

// A deferred parameter line's NAME after a raw value's terminator (a call that names only its declared parameters)
// opens that parameter when the tool declares it and the call has not given it; otherwise the line is value text.
template <class Given>
[[nodiscard]] bool takes_parameter(std::ptrdiff_t index, const Given& given, const std::string& name) {
    return index >= 0 && !given(name);
}

} // namespace infernix::models::qwen3_5::frontend
