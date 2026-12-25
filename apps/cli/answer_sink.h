#pragma once

#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"

#include <cstddef>
#include <cstdio>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace infernix::cli {

// Whether a standard stream is a terminal (on Windows also the null device, where dropped bytes do not matter).
inline bool is_terminal(std::FILE* stream) {
#if defined(_WIN32)
    return _isatty(_fileno(stream)) != 0;
#else
    return isatty(fileno(stream)) != 0;
#endif
}

// The CLI's stdout carries the answer alone. On Windows a redirected stdout is a text stream that turns every LF
// into CRLF, so `--raw-output` switches it to binary first (a console keeps its text mode); other platforms
// have nothing to switch.
inline void prepare_raw_stdout() {
#if defined(_WIN32)
    if (_isatty(_fileno(stdout)) == 0) { _setmode(_fileno(stdout), _O_BINARY); }
#endif
}

// One generated call as a JSON object on its own line, the shape of an OpenAI chat tool call (without an id),
// whose `arguments` is the call's arguments JSON as a string.
inline std::string tool_call_line(const infernix::GeneratedToolCall& call) {
    const auto quoted = [](std::string_view text) {
        static constexpr char hex[] = "0123456789abcdef";
        std::string out = "\"";
        for (const char c : text) {
            const auto u = static_cast<unsigned char>(c);
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20) {
                    out += "\\u00";
                    out += hex[u >> 4];
                    out += hex[u & 15];
                } else {
                    out += c;
                }
            }
        }
        return out + '"';
    };
    return "{\"type\":\"function\",\"function\":{\"name\":" + quoted(call.name) +
           ",\"arguments\":" + quoted(call.arguments_json) + "}}";
}

// A stream's text for a terminal: the model's control characters are dropped, so that a reply cannot clear the screen,
// retitle the window, write over a line or set the clipboard (IC-D318). Newlines and tabs stay; so does every other
// character. The controls are the bytes below 0x20 and 0x7F, and U+0080 to U+009F, which some terminals obey as they
// do ESC sequences; the latter's two UTF-8 bytes may arrive in two pieces.
class TerminalText {
public:
    [[nodiscard]] std::string filter(std::string_view text) {
        std::string out;
        out.reserve(text.size() + 1U);
        for (const char c : text) {
            const auto byte = static_cast<unsigned char>(c);
            if (held_c2_) {
                held_c2_ = false;
                if (byte >= 0x80U && byte <= 0x9FU) { continue; }
                out += '\xC2';
            }
            if (byte == 0xC2U) {
                held_c2_ = true;
            } else if ((byte >= 0x20U && byte != 0x7FU) || c == '\n' || c == '\t') {
                out += c;
            }
        }
        return out;
    }

private:
    bool held_c2_ = false; // the last piece ended in the first byte of U+0080..U+00BF
};

// Writes the answer to `answer` (stdout) and the reasoning to `reasoning` (stderr). A failed write to the answer
// stream is a delivery failure: nothing more is written to it and delivery_failed() reports it, so the caller
// can stop the generation and exit with an error. Completed tool calls come from the generation's result (the
// constrained route's deltas concatenate to the same calls), so each is written once, after the content.
// A stream that is a terminal gets the model's text without its control characters (TerminalText); a file or a pipe,
// and anything with `--raw-output`, gets the bytes as they are.
class AnswerSink final : public infernix::OutputSink {
public:
    AnswerSink(std::ostream& answer, std::ostream& reasoning, bool raw, bool answer_is_terminal = false,
               bool reasoning_is_terminal = false)
        : answer_(answer), reasoning_(reasoning), raw_(raw), answer_terminal_(answer_is_terminal && !raw),
          reasoning_terminal_(reasoning_is_terminal && !raw) {}

    void start(infernix::GenerationStart) override {}

    void progress(infernix::PromptProgress) override {}

    void timing(infernix::GenerationTimingObservation) override {}

    void tool_call(infernix::ToolCallDelta) override {}

    void publish(infernix::OutputDelta delta) override {
        if (delta.channel == infernix::OutputChannel::Reasoning) {
            const std::string shown = reasoning_terminal_ ? reasoning_text_.filter(delta.text) : delta.text;
            reasoning_ << shown;
            reasoning_.flush();
            reasoning_seen_ = reasoning_seen_ || !shown.empty();
            if (!shown.empty()) { reasoning_ends_in_newline_ = shown.back() == '\n'; }
            return;
        }
        const std::string shown = answer_terminal_ ? answer_text_.filter(delta.text) : delta.text;
        write_answer(shown);
        content_seen_ = content_seen_ || !shown.empty();
        if (!shown.empty()) { content_ends_in_newline_ = shown.back() == '\n'; }
    }

    // Ends the streams: a terminating newline after unterminated or empty content (never with `--raw-output`,
    // whose output is the frontend's bytes alone), then the generation's tool calls, one line each (never with `--raw-output`).
    void finish_streams(bool successful = true,
                        const std::vector<infernix::GeneratedToolCall>& tool_calls = {}) {
        if (finished_) { return; }
        finished_ = true;
        // Raw output is the frontend's bytes alone (RX-741): no terminating newline and no tool-call record, which is
        // this CLI's own rendering of a parsed call (a raw stream parses none).
        if (!raw_) {
            if ((successful && !content_seen_ && tool_calls.empty()) || (content_seen_ && !content_ends_in_newline_)) {
                write_answer("\n");
            }
            for (const infernix::GeneratedToolCall& call : tool_calls) {
                const std::string line = tool_call_line(call);
                write_answer((answer_terminal_ ? TerminalText().filter(line) : line) + '\n');
            }
        }
        if (!failed_) {
            answer_.flush();
            failed_ = !answer_;
        }
        if (reasoning_seen_ && !reasoning_ends_in_newline_) { reasoning_ << '\n'; }
    }

    [[nodiscard]] bool delivery_failed() const { return failed_; }

private:
    void write_answer(std::string_view text) {
        if (failed_) { return; }
        answer_.write(text.data(), static_cast<std::streamsize>(text.size()));
        answer_.flush();
        failed_ = !answer_;
    }

    std::ostream& answer_;
    std::ostream& reasoning_;
    bool raw_;
    bool answer_terminal_;
    bool reasoning_terminal_;
    TerminalText answer_text_;
    TerminalText reasoning_text_;
    bool content_seen_             = false;
    bool content_ends_in_newline_   = false;
    bool reasoning_seen_            = false;
    bool reasoning_ends_in_newline_ = false;
    bool finished_                  = false;
    bool failed_                    = false;
};

} // namespace infernix::cli
