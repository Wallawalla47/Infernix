#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace infernix::models::qwen3_5::frontend {

// The canonical framing of a constrained tool call, as the tool grammar emits it (tool_grammar.cpp):
// `<tool_call>` (the model's token) `\n<function=NAME>\n`, then `<parameter=NAME>\nVALUE\n</parameter>\n` per
// parameter, then `</function>\n</tool_call>`, and `\n` before the next call's token.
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

static_assert(kCallFirstOpener.substr(std::string_view("<tool_call>").size()) == kFunctionOpen);
static_assert(kCallNextOpener.substr(1) == kCallFirstOpener);
static_assert(kQuotedClose.substr(0, kValueEnd.size()) == kValueEnd &&
              kQuotedClose.substr(kValueEnd.size(), 1) == std::string_view("\n") &&
              kQuotedClose.substr(kValueEnd.size() + 1) == kCallClose);

// The one reader of that framing, shared by the constrained route's decoder (ConstrainedToolStream, which publishes
// the calls as they are committed) and its grammar companion (ToolCallRules, which reads accepted and lookahead
// tokens, copies the state for each lookahead and rolls back to a committed copy). A value type: copying it is the
// companion's lookahead.
//
// A raw value ends at its first `\n</parameter>` (`\n` occurs in the terminator only at its start), unless it
// begins the whole call's closing lines that more text follows: the next byte after them decides (the next call's
// token, after their `\n`, or the end of the output closes the call; other text continues the value, the grammar's
// reading of a document that quotes them). When the call names only its declared parameters, a raw value's
// `\n</parameter>\n<parameter=NAME>` opens NAME only when the reader takes it; otherwise the whole line is the
// value's text. A JSON value is delimited lexically: a `\n` outside its strings at depth 0 ends it.
//
// What the framing does not decide, the reader does through its sink:
//   bool next_call()                     another call may follow a completed one (parallel calls)
//   bool function(std::string& name)     the call names function NAME; false: not a call the reader takes
//   bool defers()                        the call's parameter line after a raw value waits for its NAME
//   bool takes(const std::string& name)  that deferred line's NAME opens the next parameter (else it is text)
//   bool parameter(std::string& name)    the next parameter is NAME; false: not one the reader takes
//   bool json_value()                    the parameter's value is JSON rather than raw text
//   void value_text(std::string_view)    a raw value's bytes, in order
//   void json_text(char)                 a JSON value's byte
//   void json_depth(int)                 a JSON value's nesting after its `{` or `[`
//   bool json_end()                      the JSON value ended; false: it is not one
//   void value_end(bool last)            a raw value ended; `last`: the call's closing lines follow it
//   void call_end()                      the call is complete
// NAME arguments are the framing's buffer, which the sink may move from: the framing clears it before reading the
// next name.
class CallFraming {
public:
    enum class Phase : std::uint8_t {
        Opener,       // a call's opener; after a call, `\n` first (or its closing lines' decision)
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

        friend bool operator==(const Key&, const Key&) = default;
    };

    [[nodiscard]] Key key() const noexcept {
        return {phase_, matched_, held_, called_, closing_, deferred_, json_, quoted_, escaped_, depth_};
    }

    // A framing in the state `key` names, before any name byte.
    [[nodiscard]] static CallFraming at(const Key& key) noexcept {
        CallFraming framing;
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
        return framing;
    }

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] bool invalid() const noexcept { return phase_ == Phase::Invalid; }
    // Bytes of the current literal matched (the `<` of a parameter or close, the `\n` after a call).
    [[nodiscard]] std::size_t matched() const noexcept { return matched_; }
    // Whether a call's closing lines were read and the next byte decides what they are.
    [[nodiscard]] bool closing() const noexcept { return closing_ && phase_ == Phase::Opener; }
    // Between calls: no call open, none partly read, and no closing lines waiting for their decision.
    [[nodiscard]] bool between_calls() const noexcept { return phase_ == Phase::Opener && matched_ == 0 && !closing_; }
    // Whether a call's closing lines were read (its own, or the closing lines still waiting for their decision).
    [[nodiscard]] bool after_call() const noexcept { return phase_ == Phase::Opener && (called_ || closing_); }
    // Whether the model's `<tool_call>` token, read now, opens the next call (after a call and its `\n`).
    [[nodiscard]] bool opens_next(bool parallel) const noexcept { return parallel && after_call() && matched_ == 1; }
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
                // After the closing lines: `\n` and the next call's token close the call; other text continues
                // its last value.
                if (matched_ == 0 && byte == '\n') {
                    matched_ = 1;
                    return;
                }
                if (matched_ == 0 && token) { // no value holds the token, and no call follows without `\n`
                    phase_ = Phase::Invalid;
                    return;
                }
                if (!token) {
                    continue_value(byte, sink);
                    return;
                }
                closing_ = false;
                sink.value_end(true);
                end_call(sink); // the `\n` already matched the next opener's
            }
            if (called_ && !sink.next_call()) {
                phase_ = Phase::Invalid;
            } else if (match(called_ ? kCallNextOpener : kCallFirstOpener, byte)) {
                phase_ = Phase::FunctionName;
                name_.clear();
            }
            return;
        case Phase::FunctionName:
            if (byte != '>') {
                name_.push_back(byte);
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
                phase_   = Phase::Value;
            }
            return;
        case Phase::Parameters:
            if (matched_ == 0) {
                if (byte == '<') {
                    matched_ = 1;
                } else {
                    phase_ = Phase::Invalid;
                }
            } else if (byte == kParameterOpen[1]) {
                // Another parameter: the raw value ended, unless the call's parameter line waits for its name.
                if (closing_) {
                    if (sink.defers()) {
                        deferred_ = true;
                    } else {
                        closing_ = false;
                        sink.value_end(false);
                    }
                }
                phase_   = Phase::ParameterOpen;
                matched_ = 2;
            } else if (byte == kCallClose[1]) {
                phase_   = Phase::CallClose;
                matched_ = 2;
            } else {
                phase_ = Phase::Invalid;
            }
            return;
        case Phase::ParameterOpen:
            if (match(kParameterOpen, byte)) {
                phase_ = Phase::ParameterName;
                name_.clear();
            }
            return;
        case Phase::CallClose:
            if (match(kCallClose, byte)) {
                if (closing_) {
                    phase_ = Phase::Opener; // the next byte decides
                } else {
                    end_call(sink);
                }
            }
            return;
        case Phase::ParameterName:
            if (byte == '>') {
                name_parameter(sink);
            } else if (byte == '<' || byte == '\r' || byte == '\n') {
                phase_ = Phase::Invalid;
            } else {
                name_.push_back(byte);
            }
            return;
        case Phase::Value:
            if (json_) {
                json_byte(byte, sink);
            } else {
                raw_byte(byte, sink);
            }
            return;
        case Phase::ValueClose:
            if (match(json_ ? kJsonValueEnd : std::string_view("\n"), byte)) { phase_ = Phase::Parameters; }
            return;
        case Phase::Invalid: return;
        }
    }

    // The end of the output: closing lines still waiting close their call.
    template <class Sink> void end(Sink& sink) {
        if (closing()) {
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

    // A parameter name's `>`. After a raw value's terminator in a call that names only its declared parameters, a
    // name the reader takes opens that parameter; any other makes the whole line the value's text.
    template <class Sink> void name_parameter(Sink& sink) {
        if (deferred_) {
            deferred_ = false;
            if (!sink.takes(name_)) {
                closing_ = false;
                held_    = 0;
                matched_ = 0;
                sink.value_text(kValueEnd);
                sink.value_text("\n");
                sink.value_text(kParameterOpen);
                sink.value_text(name_);
                sink.value_text(">");
                phase_ = Phase::Value;
                return;
            }
            closing_ = false;
            sink.value_end(false);
        }
        phase_ = sink.parameter(name_) ? Phase::ValueStart : Phase::Invalid;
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
        phase_             = Phase::Value;
        sink.value_text(kQuotedClose);
        if (newline) { raw_byte('\n', sink); }
        raw_byte(byte, sink);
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
    std::string name_;              // the function or parameter name being read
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
