// RX-740: a Windows executable built with infernix_utf8_manifest receives its narrow arguments as UTF-8,
// whatever the system's ANSI code page: this test starts itself with a wide command line holding characters no
// Western ANSI code page has (CJK, an emoji) and checks the bytes its narrow argv carries. CPU only.
#ifdef _WIN32

#include <windows.h>

#include <cstdio>
#include <cstring>
#include <string>

namespace {

// "héllo 日本 \U0001F600" in UTF-8.
constexpr const char* kExpected = "h\xC3\xA9llo \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x98\x80";
constexpr const wchar_t* kWideArgument = L"héllo 日本 \U0001F600";

int child(int argc, char** argv) {
    if (GetACP() != CP_UTF8) {
        std::fprintf(stderr, "the process's ANSI code page is %u, not UTF-8 (manifest not applied)\n", GetACP());
        return 1;
    }
    if (argc != 3 || std::strcmp(argv[2], kExpected) != 0) {
        std::fprintf(stderr, "the narrow argument did not arrive as UTF-8\n");
        return 2;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--child") == 0) { return child(argc, argv); }

    wchar_t path[MAX_PATH * 4];
    const DWORD length = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(sizeof(path) / sizeof(path[0])));
    if (length == 0 || length >= sizeof(path) / sizeof(path[0])) {
        std::fprintf(stderr, "cannot name this executable\n");
        return 1;
    }
    std::wstring command = L"\"" + std::wstring(path, length) + L"\" --child \"" + kWideArgument + L"\"";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &process)) {
        std::fprintf(stderr, "CreateProcessW failed: %lu\n", GetLastError());
        return 1;
    }
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (code != 0) {
        std::fprintf(stderr, "the child saw a wrong argument (exit %lu)\n", code);
        return 1;
    }
    std::printf("utf8 argv ok\n");
    return 0;
}

#else

int main() { return 0; }

#endif
