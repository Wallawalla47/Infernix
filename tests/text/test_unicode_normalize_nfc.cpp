// normalize_nfc: its result, its invalid-UTF-8 diagnostic and the release of utf8proc's malloc buffer when the
// result string cannot be allocated (RX-472).

#include "text/unicode.h"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

namespace uni = infernix::text::unicode_internal;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// When armed, the next allocation of at least this many bytes through operator new fails, as a result string
// the heap cannot supply would.
constexpr std::size_t fail_threshold = 400000;
bool fail_next_large                 = false;

// Bytes the process holds privately: a malloc'd block of this size returns to the system when freed.
std::size_t private_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                         sizeof(counters));
    return counters.PrivateUsage;
#else
    unsigned long long pages = 0;
    unsigned long long resident = 0;
    std::FILE* file = std::fopen("/proc/self/statm", "r");
    if (file == nullptr) { return 0; }
    if (std::fscanf(file, "%llu %llu", &pages, &resident) != 2) { resident = 0; }
    std::fclose(file);
    return static_cast<std::size_t>(resident) * 4096U;
#endif
}

} // namespace

void* operator new(std::size_t size) {
    if (fail_next_large && size >= fail_threshold) {
        fail_next_large = false;
        throw std::bad_alloc();
    }
    if (void* block = std::malloc(size == 0 ? 1 : size)) { return block; }
    throw std::bad_alloc();
}

namespace {

void test_result_and_diagnostic() {
    expect(uni::normalize_nfc("Title. e\xCC\x81x") == "Title. \xC3\xA9x", "a composition was not applied");
    expect(uni::normalize_nfc("plain ascii") == "plain ascii", "ASCII text changed");
    bool rejected = false;
    try {
        (void)uni::normalize_nfc("\xC3\xA9\xFF");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "malformed UTF-8 was not rejected as invalid_argument");
}

void test_no_leak_when_result_allocation_fails() {
    std::string text;
    for (int i = 0; i < 200000; ++i) { text += "e\xCC\x81"; } // NFC halves it to 400,000 bytes
    expect(uni::normalize_nfc(text).size() == 400000, "the fixture does not produce the expected result");

    constexpr int rounds = 100;
    const std::size_t before = private_bytes();
    int thrown               = 0;
    for (int i = 0; i < rounds; ++i) {
        fail_next_large = true;
        try {
            (void)uni::normalize_nfc(text);
        } catch (const std::bad_alloc&) {
            ++thrown;
        }
        fail_next_large = false;
    }
    const std::size_t after = private_bytes();
    expect(thrown == rounds, "the injected allocation failure did not reach normalize_nfc's result string");
#ifdef INFERNIX_MEMORY_CHECKS
    constexpr std::size_t kAllowance = std::size_t{1} << 30U; // the checker keeps freed memory for a while: nothing to see here
#else
    constexpr std::size_t kAllowance = 10U * 1024U * 1024U; // a leak costs 400 kB a round, 40 MB in all: allocator noise only
#endif
    expect(after < before + kAllowance,
           "normalize_nfc leaked utf8proc's buffer when the result string could not be allocated: grew " +
               std::to_string((after - before) / 1024) + " KiB");
}

// The canonical order by its definition: neighbours of falling class change places until none are left.
std::u32string ordered(std::u32string marks, const std::vector<int>& classes) {
    const auto rank = [&](char32_t c) { return classes[c - 0x300]; };
    for (bool moved = true; moved;) {
        moved = false;
        for (std::size_t i = 1; i < marks.size(); ++i) {
            if (rank(marks[i]) > 0 && rank(marks[i - 1]) > rank(marks[i])) {
                std::swap(marks[i - 1], marks[i]);
                moved = true;
            }
        }
    }
    return marks;
}

void append(std::string& out, char32_t c) { // U+0300 to U+036F, two bytes
    out.push_back(static_cast<char>(0xC0 | (c >> 6)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
}

// IC-D289: runs of combining marks below and above the length where the sort changes its method, and one of 400 KB, which took
// more than a minute.
void test_combining_marks() {
    // Classes of a few marks that neither decompose nor compose with x: 230 above, 220 below, 202 attached, 1 overlay, 0 joiner.
    std::vector<int> classes(0x70, 0);
    const std::vector<std::pair<char32_t, int>> known{{0x30D, 230}, {0x30E, 230}, {0x316, 220}, {0x317, 220},
                                                      {0x321, 202}, {0x322, 202}, {0x334, 1},   {0x336, 1},   {0x34F, 0}};
    for (const auto& [mark, rank] : known) { classes[mark - 0x300] = rank; }
    std::mt19937 random(289);
    for (int round = 0; round < 400; ++round) {
        std::u32string marks;
        const int length = 1 + static_cast<int>(random() % 90);
        for (int i = 0; i < length; ++i) {
            const auto pick = random() % (round % 4 == 0 ? known.size() : known.size() - 1); // a joiner ends a run
            marks.push_back(known[pick].first);
        }
        std::string text = "x", expected = "x";
        for (const char32_t c : marks) { append(text, c); }
        for (const char32_t c : ordered(marks, classes)) { append(expected, c); }
        expect(uni::normalize_nfc(text) == expected, "combining marks are not in canonical order");
        if (failures != 0) { return; }
    }
    std::string long_run = "x";
    for (int i = 0; i < 200'000; ++i) { append(long_run, i < 100'000 ? 0x30D : 0x316); }
    const auto began = std::chrono::steady_clock::now();
    const std::string sorted = uni::normalize_nfc(long_run);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    std::string expected = "x";
    for (int i = 0; i < 200'000; ++i) { append(expected, i < 100'000 ? 0x316 : 0x30D); }
    expect(sorted == expected, "a long run of combining marks is not in canonical order");
    expect(seconds < 5.0, "200,000 combining marks took " + std::to_string(seconds) + " s");
}

} // namespace

int main() {
    test_result_and_diagnostic();
    test_combining_marks();
    test_no_leak_when_result_allocation_fails();
    return failures == 0 ? 0 : 1;
}
