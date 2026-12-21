// normalize_nfc: its result, its invalid-UTF-8 diagnostic and the release of utf8proc's malloc buffer when the
// result string cannot be allocated (RX-472).

#include "text/unicode.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>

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
    // A leak costs 400 kB a round, 40 MB in all; the allowance covers allocator noise only.
    expect(after < before + 10U * 1024U * 1024U,
           "normalize_nfc leaked utf8proc's buffer when the result string could not be allocated: grew " +
               std::to_string((after - before) / 1024) + " KiB");
}

} // namespace

int main() {
    test_result_and_diagnostic();
    test_no_leak_when_result_allocation_fails();
    return failures == 0 ? 0 : 1;
}
