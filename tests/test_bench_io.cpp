// CPU tests of the benchmarks' shared file helpers (bench/common/bench_io.h) and the decode-quality generation file
// (bench/decode_quality): the behaviours a measurement's output depends on, with no Engine and no GPU.

#include "bench_io.h"
#include "bench_lock.h"
#include "decode_quality_file.h"
#include "decode_quality_report.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

template <class Exception = std::exception, class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const Exception&) { return true; }
    return false;
}

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

void spit(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

fs::path scratch() {
    const fs::path dir = fs::temp_directory_path() / ("infernix_bench_io_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    return dir;
}

void test_parsing() {
    check(bench_io::parse_u64("42", "n") == 42, "parse_u64 reads a number");
    for (const char* bad : {"", "12x", " 1", "-1", "+1", "1.5", "99999999999999999999999"}) {
        check(throws<std::invalid_argument>([&] { (void)bench_io::parse_u64(bad, "n"); }), std::string("parse_u64 refuses `") + bad + "`");
    }
    check(throws<std::invalid_argument>([] { (void)bench_io::parse_count("0", "repeat", 1); }), "parse_count refuses 0 below its minimum");
    check(bench_io::parse_count("7", "repeat", 1, 9) == 7, "parse_count accepts a value in range");
}

void test_staged_output_and_aliases(const fs::path& dir) {
    const fs::path target = dir / "report.json";
    spit(target, "old");
    {
        bench_io::StagedOutput out(target);
        out.stream() << "half";
        // destroyed without commit: the earlier file stays, no sibling is left behind
    }
    check(slurp(target) == "old", "an uncommitted staged output leaves the earlier file");
    std::size_t files = 0;
    for (const auto& entry : fs::directory_iterator(dir)) { files += entry.is_regular_file() ? 1 : 0; }
    check(files == 1, "an uncommitted staged output leaves no sibling");
    {
        bench_io::StagedOutput out(target);
        out.stream() << "new";
        out.commit();
    }
    check(slurp(target) == "new", "a committed staged output replaces the file");
    check(throws<std::runtime_error>([&] { bench_io::StagedOutput out(dir / "missing" / "x.json"); }),
          "an unwritable destination fails when the staged output opens");

    check(bench_io::same_file(dir / "a.txt", dir / "." / "a.txt"), "a lexical alias of a missing file is the same file");
    spit(dir / "a.txt", "x");
    check(bench_io::same_file(dir / "a.txt", dir / "." / "a.txt"), "a lexical alias of an existing file is the same file");
    check(!bench_io::same_file(dir / "a.txt", dir / "b.txt"), "different files differ");
    check(throws<std::invalid_argument>([&] { bench_io::refuse_alias(dir / "a.txt", {dir / "b.txt", dir / "." / "a.txt"}, "output"); }),
          "refuse_alias names an input the output aliases");
    bench_io::refuse_alias(dir / "a.txt", {fs::path{}, dir / "b.txt"}, "output");
}

void test_exclusive_lock(const fs::path& dir) {
    bench_io::ExclusiveFile first(dir / "w.lock");
    check(throws<std::runtime_error>([&] { bench_io::ExclusiveFile second(dir / "w.lock"); }), "a second writer lock is refused");
}

struct ThrowingSpawn {
    int* calls;
    template <class Worker>
    std::thread operator()(Worker& worker) const {
        if (++*calls == 2) { throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again)); }
        return std::thread(worker);
    }
};

void test_partial_thread_start() {
    std::atomic<int> started{0};
    std::atomic<bool> cancelled{false};
    int calls = 0;
    // The second thread cannot be created: the first is told to stop and joined, and the error comes out as an
    // exception (a joinable thread destroyed by the unwind would have ended the process).
    const bool ok = throws<std::system_error>([&] {
        bench_io::run_workers(
            3,
            [&] {
                ++started;
                while (!cancelled.load()) { std::this_thread::yield(); }
            },
            [&] { cancelled = true; }, ThrowingSpawn{&calls});
    });
    check(ok, "a failed thread start surfaces as an exception");
    check(started.load() == 1, "the thread started before the failure ran and was joined");
}

void test_prompt_records() {
    using decode_quality::prompt_records;
    const auto lf = prompt_records("a\nb\n<<<END>>>\nc\n<<<END>>>\n");
    check(lf.size() == 2 && lf[0] == "a\nb" && lf[1] == "c", "LF records");
    const auto crlf = prompt_records("a\r\nb\r\n<<<END>>>\r\nc\r\n<<<END>>>\r\n");
    check(crlf == lf, "CRLF records equal the LF ones");
    const auto eof = prompt_records("a\n<<<END>>>\nc\n<<<END>>>");
    check(eof.size() == 2 && eof[1] == "c", "a last delimiter without a newline still ends its record");
    check(prompt_records("a\n<<<END>>>\n\n  \n").size() == 1, "trailing blank lines are ignored");
    check(throws<std::runtime_error>([] { (void)prompt_records("a\n<<<END>>>\nunfinished\n"); }), "an unterminated record is an error");
    // the copy_prompts layout: the record ends with an empty line before the delimiter
    check(prompt_records("x\n\n<<<END>>>\n")[0] == "x\n", "a record keeps its trailing empty line");
}

void test_generation_file(const fs::path& dir) {
    namespace dq = decode_quality;
    dq::File<std::int32_t> file;
    file.header = {.max_context = 3200, .prefill_chunk = 4096, .new_tokens = 3, .temperature = 0.0};
    file.segments.push_back({.offset = 0, .prompt_tokens = 2, .prompt_digest = 0x1234, .generated = {5, 6, 7}});
    file.segments.push_back({.offset = 9, .prompt_tokens = 2, .prompt_digest = 0xabcdef, .generated = {1, 2, 3}});
    std::string text = dq::format_header(file.header);
    for (const auto& s : file.segments) { text += dq::format_row(s); }
    spit(dir / "gen.txt", text);
    const auto back = dq::read_generation<std::int32_t>((dir / "gen.txt").string());
    check(back.segments.size() == 2 && back.segments[1].generated == std::vector<std::int32_t>({1, 2, 3}) &&
              back.segments[1].prompt_digest == 0xabcdef && back.header.max_context == 3200 && back.header.new_tokens == 3,
          "a generation file round-trips");
    spit(dir / "gen_crlf.txt", [&] {
        std::string crlf;
        for (const char c : text) { crlf += c == '\n' ? std::string("\r\n") : std::string(1, c); }
        return crlf;
    }());
    check(dq::read_generation<std::int32_t>((dir / "gen_crlf.txt").string()).segments.size() == 2, "a CRLF generation file reads");

    // a malformed token between valid ones is an error naming its line, not a shorter segment
    for (const std::string row : {"0 2 0000000000001234 5 x 7\n", "0 2 0000000000001234 5 6x 7\n", "0 2 0000000000001234 5  7\n",
                                  "0 2 0000000000001234 5 -6\n", "0 2 12 5 6\n", "0 2\n", "0 2 0000000000001234 5 6 \n"}) {
        spit(dir / "bad.txt", dq::format_header(file.header) + row);
        std::string message;
        try {
            (void)dq::read_generation<std::int32_t>((dir / "bad.txt").string());
        } catch (const std::runtime_error& e) { message = e.what(); }
        check(message.find("line 2") != std::string::npos, "a malformed row is rejected with its line: " + row);
    }
    // RX-801: each header field exactly once (a duplicate in place of temperature must not default to greedy), and a
    // finite temperature. RX-802: a row with fewer ids than new_tokens was cut.
    for (const std::string head :
         {"#decode_quality 2 max_context=3200 prefill_chunk=4096 new_tokens=3 max_context=3200\n",
          "#decode_quality 2 max_context=3200 prefill_chunk=4096 new_tokens=3 temperature=0.5 temperature=0.5\n",
          "#decode_quality 2 max_context=3200 prefill_chunk=4096 new_tokens=3 temperature=nan\n",
          "#decode_quality 2 max_context=3200 prefill_chunk=4096 new_tokens=3 temperature=inf\n"}) {
        spit(dir / "dup.txt", head + "0 2 0000000000001234 5 6 7\n");
        check(throws<std::runtime_error>([&] { (void)dq::read_generation<std::int32_t>((dir / "dup.txt").string()); }),
              "a header with a repeated, missing or non-finite field is refused: " + head);
    }
    spit(dir / "cut.txt", dq::format_header(file.header) + "0 2 0000000000001234 5 6\n");
    check(throws<std::runtime_error>([&] { (void)dq::read_generation<std::int32_t>((dir / "cut.txt").string()); }),
          "a row with fewer ids than new_tokens is refused");
    // A file of the earlier format (no header, no digests) still reads: flagged legacy, so no prompt-identity check.
    spit(dir / "old.txt", "0 2 5 6 7\n9 2 1 2 3\n\n");
    const auto old = dq::read_generation<std::int32_t>((dir / "old.txt").string());
    check(old.legacy && old.segments.size() == 2 && old.segments[0].offset == 0 && old.segments[0].prompt_tokens == 2 &&
              old.segments[0].generated == std::vector<std::int32_t>({5, 6, 7}) && old.segments[1].offset == 9 &&
              old.header.max_context == 0,
          "an old-format file reads as legacy");
    check(!back.legacy, "a current file is not legacy");
    dq::require_same_segments("a", old, "b", old);
    spit(dir / "old_bad.txt", "0 2 5 x 7\n");
    check(throws<std::runtime_error>([&] { (void)dq::read_generation<std::int32_t>((dir / "old_bad.txt").string()); }),
          "a malformed old-format row is still rejected");
    spit(dir / "oldhead.txt", "#decode_quality 9 x=1\n");
    check(throws<std::runtime_error>([&] { (void)dq::read_generation<std::int32_t>((dir / "oldhead.txt").string()); }),
          "an unknown header version is refused");

    // a missing or reordered segment does not pair unrelated prompts
    dq::File<std::int32_t> shorter = back, swapped = back;
    shorter.segments.pop_back();
    std::swap(swapped.segments[0], swapped.segments[1]);
    check(throws<std::runtime_error>([&] { dq::require_same_segments("a", back, "b", shorter); }), "a missing segment is refused");
    check(throws<std::runtime_error>([&] { dq::require_same_segments("a", back, "b", swapped); }), "a reordered segment is refused");
    dq::require_same_segments("a", back, "b", back);
    // same offset and length but another prompt
    dq::File<std::int32_t> edited = back;
    edited.segments[0].prompt_digest ^= 1;
    check(throws<std::runtime_error>([&] { dq::require_same_segments("a", back, "b", edited); }), "another prompt of the same length is refused");

    dq::File<std::int32_t> sampled = back;
    sampled.header.temperature = 0.7;
    check(throws<std::runtime_error>([&] { dq::require_greedy("s", sampled); }), "sampled output is not judged");
    dq::require_greedy("g", back);

    const std::vector<std::int32_t> prompt{1, 2, 3};
    const std::vector<std::int32_t> other{1, 2, 4};
    check(dq::prompt_digest(prompt, 0, 3) != dq::prompt_digest(other, 0, 3), "the digest distinguishes prompts of one length");
    check(dq::prompt_digest(prompt, 1, 2) == dq::prompt_digest(std::vector<std::int32_t>{2, 3}, 0, 2), "the digest covers the range only");
}

void test_report(const fs::path& dir) {
    // a file name holding a tab, a quote and a backslash is serialized, not interpolated
    const std::string name = std::string("dir\\with\ttab \"quoted\"") + '\x01' + ".txt";
    const auto report = decode_quality::build_report(
        "lossless", {{name, {{.offset = 4, .tokens = 3, .agree = 2, .logprob = -1.5, .regret = 0.25}}}}, "corpus", true);
    decode_quality::ReportRun a{"a"}, b{"b"};
    for (std::size_t i = 0; i < 256; ++i) {
        a.segments.push_back({.offset = i, .prompt_tokens = 2, .prompt_digest = i % 4, .tokens = 2, .agree = 1});
    }
    b.segments = a.segments;
    auto pairs = decode_quality::build_report("lossless", {a, b}, "corpus", true);
    check(pairs["unique_prompts"] == 4 && pairs["source_clusters"] == 4 &&
          pairs["paired_agreement"][0]["cluster_mean_delta_95"].is_null(), "repeated prompts do not narrow confidence");
    for (std::size_t i = 0; i < a.segments.size(); ++i) { a.segments[i].prompt_digest = i; }
    check(decode_quality::build_report("lossless", {a}, "corpus", false)["source_clusters"] == 1,
          "overlap connects raw windows transitively");
    for (auto& row : a.segments) { row.offset *= 2; }
    b.segments = a.segments;
    for (auto& row : b.segments) { row.agree = 2; }
    pairs = decode_quality::build_report("lossless", {a, b}, "corpus", false);
    check(pairs["source_clusters"] == 256 && pairs["paired_agreement"][0]["cluster_mean_delta_95"][0] == 0.5,
          "disjoint windows contribute one paired difference each");
    b.legacy = true;
    check(decode_quality::build_report("lossless", {a, b}, "corpus", false)["paired_agreement"][0]["cluster_mean_delta_95"].is_null(),
          "legacy rows cannot certify their identity");
    const fs::path path = dir / "report.json";
    spit(path, "previous");
    decode_quality::write_report(path, report);
    const auto parsed = nlohmann::json::parse(slurp(path));
    check(parsed.at("runs").at(0).at("file").get<std::string>() == name, "the report parses and returns the file name exactly");
    check(parsed.at("runs").at(0).at("segments").at(0).at("agree") == 2, "the report keeps its numbers");
    check(throws<std::runtime_error>([&] { decode_quality::write_report(dir / "missing" / "r.json", report); }),
          "a report that cannot be written is an error");
}

} // namespace

int main() {
    const fs::path dir = scratch();
    try {
        test_parsing();
        test_staged_output_and_aliases(dir);
        test_exclusive_lock(dir);
        test_partial_thread_start();
        test_prompt_records();
        test_generation_file(dir);
        test_report(dir);
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (failures == 0) { std::cout << "bench io tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
