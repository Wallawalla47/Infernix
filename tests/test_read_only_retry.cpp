// Deterministic P1 regression test: intercept ReadFile in this process's import table and fail
// selected unbuffered submissions, then let the real call through. This exercises the actual
// Windows retry path, not a reimplementation.
#if !defined(_WIN32)
int main() { return 77; }
#else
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
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr std::size_t kBlock  = 4096;
constexpr std::size_t kBlocks = 8;

using ReadFileFn = BOOL(WINAPI*)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);

ReadFileFn g_real_read_file = nullptr;
IMAGE_THUNK_DATA64* g_read_file_thunk = nullptr;
DWORD g_old_protect = 0;
int g_calls = 0;
int g_consumed = 0;
int g_fail_first = 0;
bool g_fail_all = false;
DWORD g_failure = ERROR_NO_SYSTEM_RESOURCES;

std::byte pattern(std::uint64_t block, std::size_t byte) {
    return static_cast<std::byte>((block * 131U + byte * 7U + 3U) & 0xFFU);
}

BOOL WINAPI mock_read_file(HANDLE file, LPVOID buffer, DWORD bytes, LPDWORD read, LPOVERLAPPED overlapped) {
    const int call = g_calls++;
    if (g_fail_all || call < g_fail_first) {
        ::SetLastError(g_failure);
        return FALSE;
    }
    return g_real_read_file(file, buffer, bytes, read, overlapped);
}

// Replace the main module's import of ReadFile with mock_read_file; returns false if not found.
bool hook_read_file() {
    HMODULE module = ::GetModuleHandleW(nullptr);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(reinterpret_cast<const std::byte*>(module) + dos->e_lfanew);
    const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    auto* descriptor = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(
        reinterpret_cast<std::byte*>(module) + directory.VirtualAddress);
    for (; descriptor->Name != 0; ++descriptor) {
        const auto* dll = reinterpret_cast<const char*>(reinterpret_cast<std::byte*>(module) + descriptor->Name);
        if (_stricmp(dll, "KERNEL32.dll") != 0 && _stricmp(dll, "KernelBase.dll") != 0) { continue; }
        auto* thunk = reinterpret_cast<IMAGE_THUNK_DATA64*>(
            reinterpret_cast<std::byte*>(module) + descriptor->FirstThunk);
        auto* original = reinterpret_cast<IMAGE_THUNK_DATA64*>(
            reinterpret_cast<std::byte*>(module) + descriptor->OriginalFirstThunk);
        for (; thunk->u1.Function != 0; ++thunk, ++original) {
            if (IMAGE_SNAP_BY_ORDINAL(original->u1.Ordinal)) { continue; }
            const auto* name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(
                reinterpret_cast<std::byte*>(module) + original->u1.AddressOfData);
            if (std::strcmp(reinterpret_cast<const char*>(name->Name), "ReadFile") != 0) { continue; }
            if (!::VirtualProtect(&thunk->u1.Function, sizeof(void*), PAGE_READWRITE, &g_old_protect)) { return false; }
            g_read_file_thunk  = thunk;
            g_real_read_file   = reinterpret_cast<ReadFileFn>(thunk->u1.Function);
            thunk->u1.Function = reinterpret_cast<ULONGLONG>(&mock_read_file);
            ::VirtualProtect(&thunk->u1.Function, sizeof(void*), g_old_protect, &g_old_protect);
            ::FlushInstructionCache(::GetCurrentProcess(), &thunk->u1.Function, sizeof(void*));
            return true;
        }
    }
    return false;
}

void unhook_read_file() {
    if (g_read_file_thunk == nullptr) { return; }
    DWORD old = 0;
    ::VirtualProtect(&g_read_file_thunk->u1.Function, sizeof(void*), PAGE_READWRITE, &old);
    g_read_file_thunk->u1.Function = reinterpret_cast<ULONGLONG>(g_real_read_file);
    ::VirtualProtect(&g_read_file_thunk->u1.Function, sizeof(void*), old, &old);
    g_read_file_thunk = nullptr;
}

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::vector<std::byte> make_file(const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    std::vector<std::byte> block(kBlock);
    for (std::uint64_t b = 0; b < kBlocks; ++b) {
        for (std::size_t k = 0; k < kBlock; ++k) { block[k] = pattern(b, k); }
        out.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(kBlock));
    }
    out.close();
    std::vector<std::byte> storage((2 * kBlock) + kBlock, std::byte{0});
    const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
    const std::size_t shift = (kBlock - address % kBlock) % kBlock;
    return std::vector<std::byte>(storage.begin() + static_cast<std::ptrdiff_t>(shift), storage.end());
}

void read_one(const infernix::ReadOnlyFile& file, std::span<std::byte> ring, std::size_t block, bool& bytes_ok) {
    const std::uint64_t offset = block * kBlock;
    file.read_direct_blocks(std::span<const std::uint64_t>(&offset, 1), kBlock, ring.first(kBlock),
                            [&](std::size_t, std::span<const std::byte> data) {
                                ++g_consumed;
                                for (std::size_t k = 0; k < kBlock; ++k) { bytes_ok &= data[k] == pattern(block, k); }
                            });
}

struct Scenario {
    DWORD code;
    const char* name;
};

} // namespace

int main() {
    if (!hook_read_file()) {
        std::fprintf(stderr, "FAIL: ReadFile import not found; cannot inject\n");
        return 1;
    }
    const auto path = infernix::test::unique_temp_path("infernix_read_retry_test.bin");
    auto ring = make_file(path);
    const infernix::ReadOnlyFile file(path, infernix::FileMapping::None);

    // Normal read: no injected failure, exactly one successful submission and one consume.
    g_calls = 0; g_consumed = 0; g_fail_first = 0; g_fail_all = false;
    bool bytes_ok = true;
    read_one(file, ring, 1, bytes_ok);
    check(bytes_ok, "normal read carries its bytes");
    check(g_consumed == 1, "normal read consumes exactly once");
    check(g_calls == 1, "normal read submits once (observed " + std::to_string(g_calls) + ")");

    // Three transient submission failures for each retryable code, then success.
    const Scenario transient[] = {
        {ERROR_NO_SYSTEM_RESOURCES, "ERROR_NO_SYSTEM_RESOURCES"},
        {ERROR_NOT_ENOUGH_MEMORY, "ERROR_NOT_ENOUGH_MEMORY"},
        {ERROR_NOT_ENOUGH_QUOTA, "ERROR_NOT_ENOUGH_QUOTA"},
    };
    for (const auto& scenario : transient) {
        g_calls = 0; g_consumed = 0; g_fail_first = 3; g_fail_all = false; g_failure = scenario.code;
        bool ok = true;
        bool threw = false;
        try { read_one(file, ring, 2, ok); } catch (const std::exception& error) {
            threw = true;
            std::fprintf(stderr, "%s threw: %s\n", scenario.name, error.what());
        }
        check(!threw, std::string(scenario.name) + " is retried to success");
        check(ok, std::string(scenario.name) + " retried read carries its bytes");
        check(g_consumed == 1, std::string(scenario.name) + " retried read is consumed exactly once");
        check(g_calls == 4, std::string(scenario.name) + " uses three failed submissions + one success (observed " +
                                 std::to_string(g_calls) + ")");
    }

    // Persistent transient failure: 12 retries after the initial attempt, then the actual error.
    g_calls = 0; g_consumed = 0; g_fail_first = 0; g_fail_all = true; g_failure = ERROR_NO_SYSTEM_RESOURCES;
    const auto began = std::chrono::steady_clock::now();
    bool persistent_threw = false;
    std::error_code persistent_code;
    try { read_one(file, ring, 3, bytes_ok); } catch (const std::system_error& error) {
        persistent_threw = true;
        persistent_code  = error.code();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count();
    const int persistent_attempts = g_calls;
    check(persistent_threw, "persistent transient failures throw");
    check(persistent_code.value() == ERROR_NO_SYSTEM_RESOURCES, "the actual Win32 error is preserved");
    check(g_calls == 13, "12 retries plus the initial submission are attempted (observed " +
                             std::to_string(g_calls) + ")");

    // Permanent error: not retried.
    g_calls = 0; g_consumed = 0; g_fail_all = true; g_failure = ERROR_ACCESS_DENIED;
    bool permanent_threw = false;
    std::error_code permanent_code;
    try { read_one(file, ring, 4, bytes_ok); } catch (const std::system_error& error) {
        permanent_threw = true;
        permanent_code  = error.code();
    }
    check(permanent_threw, "a permanent submission error throws");
    check(permanent_code.value() == ERROR_ACCESS_DENIED, "the permanent error is preserved");
    check(g_calls == 1, "a permanent error is not retried (observed " + std::to_string(g_calls) + ")");

    std::fprintf(stderr, "elapsed_persistent_ms=%lld attempts=%d retries=%d\n",
                 static_cast<long long>(elapsed), persistent_attempts,
                 persistent_attempts > 0 ? persistent_attempts - 1 : 0);
    unhook_read_file();
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return failures == 0 ? 0 : 1;
}
#endif
