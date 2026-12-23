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
#endif

namespace infernix::cli {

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

// Writes the answer to `answer` (stdout) and the reasoning to `reasoning` (stderr). A failed write to the answer
// stream is a delivery failure: nothing more is written to it and delivery_failed() reports it, so the caller
// can stop the generation and exit with an error. Completed tool calls come from the generation's result (the
// constrained route's deltas concatenate to the same calls), so each is written once, after the content.
class AnswerSink final : public infernix::OutputSink {
public:
    AnswerSink(std::ostream& answer, std::ostream& reasoning, bool raw)
        : answer_(answer), reasoning_(reasoning), raw_(raw) {}

    void start(infernix::GenerationStart) override {}

    void progress(infernix::PromptProgress) override {}

    void timing(infernix::GenerationTimingObservation) override {}

    void tool_call(infernix::ToolCallDelta) override {}

    void publish(infernix::OutputDelta delta) override {
        if (delta.channel == infernix::OutputChannel::Reasoning) {
            reasoning_ << delta.text;
            reasoning_.flush();
            reasoning_seen_ = reasoning_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { reasoning_ends_in_newline_ = delta.text.back() == '\n'; }
            return;
        }
        write_answer(delta.text);
        content_seen_ = content_seen_ || !delta.text.empty();
        if (!delta.text.empty()) { content_ends_in_newline_ = delta.text.back() == '\n'; }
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
            for (const infernix::GeneratedToolCall& call : tool_calls) { write_answer(tool_call_line(call) + '\n'); }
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
    bool content_seen_              = false;
    bool content_ends_in_newline_   = false;
    bool reasoning_seen_            = false;
    bool reasoning_ends_in_newline_ = false;
    bool finished_                  = false;
    bool failed_                    = false;
};

} // namespace infernix::cli
