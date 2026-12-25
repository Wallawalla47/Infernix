#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "answer_sink.h"
#include "test_temp_path.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <streambuf>
#include <string>
#include <vector>

namespace {

using infernix::cli::AnswerSink;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << "FAILED: " << message << '\n';
    ++failures;
}

// A stdout whose every write is rejected (a full disk, a closed pipe).
class RejectingBuffer final : public std::streambuf {
protected:
    int_type overflow(int_type) override { return traits_type::eof(); }
    std::streamsize xsputn(const char*, std::streamsize) override { return 0; }
};

void content(AnswerSink& sink, const std::string& text) {
    sink.publish({infernix::OutputChannel::Content, text});
}

// What the sink leaves on stdout for a content payload (raw or not) and an optional tool call.
std::string run(const std::string& payload, bool raw, bool successful = true,
                const std::vector<infernix::GeneratedToolCall>& calls = {}) {
    std::ostringstream out, err;
    AnswerSink sink(out, err, raw);
    if (!payload.empty()) { content(sink, payload); }
    sink.finish_streams(successful, calls);
    return out.str();
}

// Child mode: the sink on the real stdout, as the CLI uses it.
int child(bool raw, const std::string& payload) {
    if (raw) { infernix::cli::prepare_raw_stdout(); }
    AnswerSink sink(std::cout, std::cerr, raw);
    if (!payload.empty()) { content(sink, payload); }
    sink.finish_streams();
    return sink.delivery_failed() ? 1 : 0;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
}

// Runs this executable as a child with stdout redirected to a file and returns the file's bytes.
std::string run_child(const std::string& exe, const std::string& mode, const std::string& payload_arg) {
    const std::filesystem::path path = infernix::test::unique_temp_path("infernix-cli-answer.bin");
    std::string command = "\"" + exe + "\" --child " + mode + " " + payload_arg + " > \"" + path.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\""; // cmd /c strips one outer pair of quotes
#endif
    const int rc = std::system(command.c_str());
    check(rc == 0, "child exits 0");
    const std::string bytes = read_file(path);
    std::filesystem::remove(path);
    return bytes;
}

} // namespace

int main(int argc, char** argv) {
    // The payload is passed as a name (cmd quoting cannot carry newlines): lf, lf_final, crlf, empty.
    const auto payload_of = [](const std::string& name) -> std::string {
        if (name == "lf") { return "a\nb"; }
        if (name == "lf_final") { return "a\nb\n"; }
        if (name == "crlf") { return "a\r\nb\r\n"; }
        return "";
    };
    if (argc == 4 && std::string(argv[1]) == "--child") { return child(std::string(argv[2]) == "raw", payload_of(argv[3])); }

    // Raw output: the frontend's bytes alone, whether or not they end in a newline, and nothing for none.
    check(run("a\nb", true) == "a\nb", "raw keeps an unterminated payload unterminated");
    check(run("a\nb\n", true) == "a\nb\n", "raw adds no second newline");
    check(run("a\r\nb\r\n", true) == "a\r\nb\r\n", "raw keeps CRLF");
    check(run("", true).empty(), "raw empty output stays empty");
    // RX-741: raw output is the frontend's bytes alone, whatever calls the result carries.
    check(run("a\nb", true, true, {{"get_weather", "{\"city\":\"Paris\"}"}}) == "a\nb",
          "raw output gets no newline and no tool-call record");
    // The ordinary answer ends with exactly one newline.
    check(run("a\nb", false) == "a\nb\n", "text answer is terminated");
    check(run("a\nb\n", false) == "a\nb\n", "terminated text answer is left alone");
    check(run("", false) == "\n", "empty successful text answer is one newline");
    check(run("", false, false).empty(), "failed empty answer writes nothing");

    // Tool calls: one JSON line each after the content; a tools-only answer has no blank line.
    {
        const std::vector<infernix::GeneratedToolCall> calls = {{"get_weather", "{\"city\":\"Paris\"}"},
                                                                {"say\"hi", "{\"t\":\"a\\nb\"}"}};
        const std::string expected =
            "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}\n"
            "{\"type\":\"function\",\"function\":{\"name\":\"say\\\"hi\",\"arguments\":\"{\\\"t\\\":\\\"a\\\\nb\\\"}\"}}\n";
        check(run("", false, true, calls) == expected, "tools-only answer writes only the call lines");
        check(run("Sure.", false, true, calls) == "Sure.\n" + expected, "content then call lines");
        check(run("Sure.\n", false, true, calls) == "Sure.\n" + expected, "terminated content then call lines");
    }

    // IC-D318: on a terminal a model's control characters are dropped (a reply must not clear the screen, retitle the
    // window or write over a line); newlines and tabs stay. A file or a pipe gets the bytes as they are.
    {
        const std::string hostile = "a\x1b[2Jb\x07\x08\x0c\x7f\r\n\tc\xC2\x9B" "31md\xC2\xA9\xE2\x80\x94" "e\n";
        const std::string shown   = "a[2Jb\n\tc31md\xC2\xA9\xE2\x80\x94" "e\n";
        for (const bool console : {false, true}) {
            std::ostringstream out, err;
            AnswerSink sink(out, err, false, console, console);
            content(sink, hostile);
            sink.publish({infernix::OutputChannel::Reasoning, hostile});
            sink.finish_streams(true);
            check(out.str() == (console ? shown : hostile), "the answer's control characters");
            check(err.str() == (console ? shown : hostile), "the reasoning's control characters");
        }
        // A sequence cut between two pieces, and a C1 control cut inside its UTF-8 bytes.
        std::ostringstream out, err;
        AnswerSink sink(out, err, false, true, true);
        content(sink, "x\x1b");
        content(sink, "]0;title\x07y\xC2");
        content(sink, "\x9Bz\xC2");
        content(sink, "\xB5\n");
        sink.finish_streams(true);
        check(out.str() == "x]0;titley" "z\xC2\xB5\n", "a control character cut between pieces");
        // A tool call's line holds the model's text too; --raw-output is the bytes alone.
        std::ostringstream calls, raw, unused;
        AnswerSink tools(calls, unused, false, true, true);
        tools.finish_streams(true, {{"say", "{\"t\":\"\x7f\"}"}});
        check(calls.str().find('\x7f') == std::string::npos, "a control character in a tool call's line");
        AnswerSink bytes(raw, unused, true, true, true);
        content(bytes, hostile);
        bytes.finish_streams(true);
        check(raw.str() == hostile, "--raw-output changed the bytes");
    }

    // A rejected write is a delivery failure, whatever comes after it.
    {
        RejectingBuffer buffer;
        std::ostream out(&buffer);
        std::ostringstream err;
        AnswerSink sink(out, err, false);
        check(!sink.delivery_failed(), "no failure before a write");
        content(sink, "text");
        check(sink.delivery_failed(), "a rejected publish is a delivery failure");
        sink.finish_streams(true);
        check(sink.delivery_failed(), "the failure persists through finish");
    }
    {
        // The failure first appears in the final newline or tool-call write.
        RejectingBuffer buffer;
        std::ostream out(&buffer);
        std::ostringstream err;
        AnswerSink sink(out, err, false);
        sink.finish_streams(true);
        check(sink.delivery_failed(), "a rejected terminating newline is a delivery failure");
    }
    {
        // An ordinary file is the control: no failure.
        const std::filesystem::path path = infernix::test::unique_temp_path("infernix-cli-answer-ok.bin");
        {
            std::ofstream file(path, std::ios::binary);
            std::ostringstream err;
            AnswerSink sink(file, err, false);
            content(sink, "ok");
            sink.finish_streams(true);
            check(!sink.delivery_failed(), "an ordinary file is delivered");
        }
        check(read_file(path) == "ok\n", "the file holds the answer");
        std::filesystem::remove(path);
    }

    // The real stdout redirected to a file (a Windows text-mode stdout would turn LF into CRLF).
    {
        const std::string exe = argv[0];
        check(run_child(exe, "raw", "lf") == "a\nb", "redirected raw stdout keeps LF and adds no newline");
        check(run_child(exe, "raw", "lf_final") == "a\nb\n", "redirected raw stdout keeps a final LF alone");
        check(run_child(exe, "raw", "crlf") == "a\r\nb\r\n", "redirected raw stdout keeps CRLF");
        check(run_child(exe, "raw", "empty").empty(), "redirected raw stdout is empty for no output");
    }

    if (failures != 0) { return 1; }
    std::cout << "cli answer sink ok\n";
    return 0;
}
