// Windows: a ReadFile refused at submission with a transient resource error is submitted again;
// a persistent refusal or any other error fails with its own code. ReadFile is intercepted in this
// process's import table, so the real ReadOnlyFile code runs, with refusals injected where chosen.
#include "test_temp_path.h"
#include "core/read_only_file.h"

#include <windows.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr std::size_t kBlock  = 4096;
constexpr std::size_t kBlocks = 8;

using ReadFileFn = BOOL(WINAPI*)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);

ReadFileFn g_real_read_file           = nullptr;
IMAGE_THUNK_DATA64* g_read_file_thunk = nullptr;
int g_calls                           = 0;
DWORD g_failure                       = ERROR_NO_SYSTEM_RESOURCES;
std::function<bool(int)> g_refuse; // refuses submission number `call` (from 0) when it returns true

std::byte pattern(std::uint64_t block, std::size_t byte) {
    return static_cast<std::byte>((block * 131U + byte * 7U + 3U) & 0xFFU);
}

BOOL WINAPI mock_read_file(HANDLE file, LPVOID buffer, DWORD bytes, LPDWORD read, LPOVERLAPPED overlapped) {
    const int call = g_calls++;
    if (g_refuse && g_refuse(call)) {
        ::SetLastError(g_failure);
        return FALSE;
    }
    return g_real_read_file(file, buffer, bytes, read, overlapped);
}

void set_import(ULONGLONG function) {
    DWORD old = 0;
    ::VirtualProtect(&g_read_file_thunk->u1.Function, sizeof(void*), PAGE_READWRITE, &old);
    g_read_file_thunk->u1.Function = function;
    ::VirtualProtect(&g_read_file_thunk->u1.Function, sizeof(void*), old, &old);
}

// Points the main module's import of ReadFile at mock_read_file; false if there is none.
bool hook_read_file() {
    auto* module         = reinterpret_cast<std::byte*>(::GetModuleHandleW(nullptr));
    const auto* dos      = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
    const auto* nt       = reinterpret_cast<const IMAGE_NT_HEADERS64*>(module + dos->e_lfanew);
    const auto& imports  = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    auto* descriptor     = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(module + imports.VirtualAddress);
    for (; descriptor->Name != 0; ++descriptor) {
        const auto* dll = reinterpret_cast<const char*>(module + descriptor->Name);
        if (_stricmp(dll, "KERNEL32.dll") != 0 && _stricmp(dll, "KernelBase.dll") != 0) { continue; }
        auto* thunk    = reinterpret_cast<IMAGE_THUNK_DATA64*>(module + descriptor->FirstThunk);
        auto* original = reinterpret_cast<IMAGE_THUNK_DATA64*>(module + descriptor->OriginalFirstThunk);
        for (; thunk->u1.Function != 0; ++thunk, ++original) {
            if (IMAGE_SNAP_BY_ORDINAL(original->u1.Ordinal)) { continue; }
            const auto* name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(module + original->u1.AddressOfData);
            if (std::strcmp(reinterpret_cast<const char*>(name->Name), "ReadFile") != 0) { continue; }
            g_read_file_thunk = thunk;
            g_real_read_file  = reinterpret_cast<ReadFileFn>(thunk->u1.Function);
            set_import(reinterpret_cast<ULONGLONG>(&mock_read_file));
            return true;
        }
    }
    return false;
}

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// A 4 KiB-aligned span of `blocks` blocks inside `storage` (unbuffered reads need an aligned buffer).
std::span<std::byte> aligned_ring(std::vector<std::byte>& storage, std::size_t blocks) {
    storage.assign((blocks + 1) * kBlock, std::byte{0});
    const auto base = reinterpret_cast<std::uintptr_t>(storage.data());
    return {storage.data() + (kBlock - base % kBlock) % kBlock, blocks * kBlock};
}

struct Outcome {
    bool threw = false;
    int code   = 0; // the system_error's code when it threw one
    int calls  = 0; // ReadFile submissions
    std::size_t consumed = 0;
    bool bytes_ok        = true;
    long long ms         = 0;
};

// Reads block offsets[i] for every i through a ring of `ring_blocks`, refusing as `refuse` says.
Outcome read_blocks(const infernix::ReadOnlyFile& file, const std::vector<std::uint64_t>& blocks,
                    std::size_t ring_blocks, DWORD error, std::function<bool(int)> refuse) {
    std::vector<std::uint64_t> offsets;
    for (const std::uint64_t b : blocks) { offsets.push_back(b * kBlock); }
    std::vector<std::byte> storage;
    const auto ring = aligned_ring(storage, ring_blocks);
    Outcome outcome;
    g_calls   = 0;
    g_failure = error;
    g_refuse  = std::move(refuse);
    const auto began = std::chrono::steady_clock::now();
    try {
        file.read_direct_blocks(offsets, kBlock, ring, [&](std::size_t i, std::span<const std::byte> data) {
            ++outcome.consumed;
            for (std::size_t k = 0; k < kBlock; ++k) { outcome.bytes_ok &= data[k] == pattern(blocks[i], k); }
        });
    } catch (const std::system_error& failure) {
        outcome.threw = true;
        outcome.code  = failure.code().value();
    } catch (const std::exception&) { outcome.threw = true; }
    outcome.ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count();
    outcome.calls = g_calls;
    g_refuse      = nullptr;
    return outcome;
}

// read_direct of the whole file (one request), refusing as `refuse` says.
Outcome read_whole(const infernix::ReadOnlyFile& file, DWORD error, std::function<bool(int)> refuse) {
    std::vector<std::byte> storage;
    const auto destination = aligned_ring(storage, kBlocks);
    Outcome outcome;
    g_calls   = 0;
    g_failure = error;
    g_refuse  = std::move(refuse);
    try {
        outcome.consumed = file.read_direct(0, destination);
        for (std::size_t k = 0; k < destination.size(); ++k) {
            outcome.bytes_ok &= destination[k] == pattern(k / kBlock, k % kBlock);
        }
    } catch (const std::system_error& failure) {
        outcome.threw = true;
        outcome.code  = failure.code().value();
    }
    outcome.calls = g_calls;
    g_refuse      = nullptr;
    return outcome;
}

} // namespace

int main() {
    if (!hook_read_file()) {
        std::fprintf(stderr, "FAIL: ReadFile import not found; cannot inject\n");
        return 1;
    }
    const auto path = infernix::test::unique_temp_path("infernix_read_retry_test.bin");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        std::vector<std::byte> block(kBlock);
        for (std::uint64_t b = 0; b < kBlocks; ++b) {
            for (std::size_t k = 0; k < kBlock; ++k) { block[k] = pattern(b, k); }
            out.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(kBlock));
        }
    }
    {
        const infernix::ReadOnlyFile file(path, infernix::FileMapping::None);
        const auto all = [](int) { return true; };

        // No refusal: one submission, one consume.
        auto o = read_blocks(file, {1}, 1, ERROR_SUCCESS, nullptr);
        check(!o.threw && o.bytes_ok && o.consumed == 1 && o.calls == 1, "a plain read submits and consumes once");

        // Three refusals of each transient code, then acceptance (none in flight: three backoffs).
        for (const auto& [code, name] : {std::pair{DWORD{ERROR_NO_SYSTEM_RESOURCES}, "ERROR_NO_SYSTEM_RESOURCES"},
                                         std::pair{DWORD{ERROR_NOT_ENOUGH_MEMORY}, "ERROR_NOT_ENOUGH_MEMORY"},
                                         std::pair{DWORD{ERROR_NOT_ENOUGH_QUOTA}, "ERROR_NOT_ENOUGH_QUOTA"}}) {
            o = read_blocks(file, {2}, 1, code, [](int call) { return call < 3; });
            check(!o.threw && o.bytes_ok && o.consumed == 1 && o.calls == 4,
                  std::string(name) + " is submitted again until accepted (calls " + std::to_string(o.calls) + ")");
        }

        // Refusals spread over a long series never add up: every other submission refused, 16 in all,
        // more than the twelve backoffs a single read may take.
        std::vector<std::uint64_t> series;
        for (std::uint64_t i = 0; i < 16; ++i) { series.push_back(i % kBlocks); }
        o = read_blocks(file, series, 1, ERROR_NO_SYSTEM_RESOURCES, [](int call) { return call % 2 == 0; });
        check(!o.threw && o.bytes_ok && o.consumed == 16 && o.calls == 32,
              "isolated refusals across a series are each retried (calls " + std::to_string(o.calls) + ")");

        // Refused while reads are in flight: submitted again once one finishes, every block read once.
        o = read_blocks(file, {0, 1, 2, 3, 4, 5, 6, 7}, 4, ERROR_NO_SYSTEM_RESOURCES,
                        [](int call) { return call >= 2 && call < 5; });
        check(!o.threw && o.bytes_ok && o.consumed == kBlocks && o.calls == 11,
              "a refusal with reads in flight is submitted again (calls " + std::to_string(o.calls) + ")");

        // A persistent refusal: the first submission and twelve more after backoffs, then its own error.
        o = read_blocks(file, {3}, 1, ERROR_NO_SYSTEM_RESOURCES, all);
        check(o.threw && o.code == ERROR_NO_SYSTEM_RESOURCES && o.calls == 13 && o.consumed == 0,
              "a persistent refusal fails with its error after 13 submissions (calls " + std::to_string(o.calls) +
                  ")");
        check(o.ms >= 8000, "a persistent refusal backs off 8.19 s in all (" + std::to_string(o.ms) + " ms)");
        std::fprintf(stderr, "persistent refusal: %d submissions, %lld ms\n", o.calls, o.ms);

        // Any other error is not retried.
        o = read_blocks(file, {4}, 1, ERROR_ACCESS_DENIED, all);
        check(o.threw && o.code == ERROR_ACCESS_DENIED && o.calls == 1, "another error fails at once");

        // read_direct follows the same rule.
        o = read_whole(file, ERROR_NO_SYSTEM_RESOURCES, [](int call) { return call < 3; });
        check(!o.threw && o.bytes_ok && o.consumed == kBlocks * kBlock && o.calls == 4,
              "read_direct submits a refused read again (calls " + std::to_string(o.calls) + ")");
        o = read_whole(file, ERROR_ACCESS_DENIED, all);
        check(o.threw && o.code == ERROR_ACCESS_DENIED && o.calls == 1, "read_direct fails at once on another error");
    }
    set_import(reinterpret_cast<ULONGLONG>(g_real_read_file));
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return failures == 0 ? 0 : 1;
}
