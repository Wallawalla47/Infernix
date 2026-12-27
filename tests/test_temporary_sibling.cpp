// core/temporary_sibling.h (candidates RX-91): the file a save writes before its rename is one it creates under a new
// name, so files it did not create stay: `<target>.tmp`, a name of its own pattern already taken (the next is used),
// a running process's file and names that only resemble the pattern. A dead process's leftover is removed; the
// object removes its own file unless published, and publishing replaces the target. A target whose own path fits and
// whose temporary name would not is saved under a shorter one, and a path Windows refuses is reported with its length.

#include "test_temp_path.h"
#include "core/temporary_sibling.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void write(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

std::string read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::string text;
    std::getline(in, text);
    return text;
}

long long own_pid() {
#ifdef _WIN32
    return ::_getpid();
#else
    return static_cast<long long>(::getpid());
#endif
}

} // namespace

int main() {
    const std::filesystem::path directory = infernix::test::unique_temp_path("temporary_sibling");
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const std::filesystem::path target = directory / "state";
    const std::string own              = "state." + std::to_string(own_pid()) + "-";
    try {
        // Not this object's: kept whatever happens.
        write(directory / "state.tmp", "user");
        // This process's id, but no object's of it: an earlier process had the same one, as in a container (IC-D346).
        write(directory / (own + "7.tmp"), "an earlier process 1");
        write(directory / "state.12x-0.tmp", "resembles");    // not the pattern
        write(directory / "other.2147483600-0.tmp", "other"); // another target's
        // A process that no longer runs (no process has this id): removed.
        write(directory / "state.2147483600-3.tmp", "stale");
        // A name outside the ANSI code page (a narrow conversion throws on Windows): skipped, kept.
        const std::filesystem::path wide = directory / std::filesystem::path(u8"state.\u4e2d\u6587-0.tmp");
        write(wide, "wide");
        // A folder of a dead process's name is not a leftover of this helper, which creates files only (DR-586).
        std::filesystem::create_directories(directory / "state.2147483600-4.tmp");
#ifdef _WIN32
        // An unpaired surrogate (NTFS takes it): no code page converts it, UTF-8 included.
        const std::filesystem::path odd = directory / std::filesystem::path(std::wstring(L"state.") + wchar_t{0xD800} + L"-0.tmp");
        write(odd, "odd");
#endif
        {
            infernix::TemporarySibling first(target);
            check(first.path() == directory / (own + "0.tmp") && !std::filesystem::exists(directory / (own + "7.tmp")),
                  "a file of this process's id that nothing here writes is removed");
            write(first.path(), "taken");
            // The same target by another spelling: the file that `first` holds stays, and the next name is used.
            infernix::TemporarySibling temporary(directory / "." / "state");
            check(read(first.path()) == "taken", "a file that this process is writing is kept");
            check(temporary.path().filename() == own + "1.tmp", "a taken name moves to the next: " + temporary.path().string());
            check(std::filesystem::exists(temporary.path()) && std::filesystem::file_size(temporary.path()) == 0,
                  "the file is created empty");
            check(!std::filesystem::exists(directory / "state.2147483600-3.tmp"), "a dead process's leftover is removed");
        }
        check(!std::filesystem::exists(directory / (own + "1.tmp")), "an unpublished file is removed");
        check(read(directory / "state.tmp") == "user", "<target>.tmp is kept");
        check(!std::filesystem::exists(directory / (own + "0.tmp")), "and the first one with its object");
        check(read(directory / "state.12x-0.tmp") == "resembles", "a name off the pattern is kept");
        check(read(directory / "other.2147483600-0.tmp") == "other", "another target's file is kept");
        check(read(wide) == "wide", "a name outside the ANSI code page is kept (and does not fail the save)");
        check(std::filesystem::is_directory(directory / "state.2147483600-4.tmp"), "a folder of a dead process's name is kept");
#ifdef _WIN32
        check(read(odd) == "odd", "a name no code page converts is kept (and does not fail the save)");
#endif

        write(target, "old");
        {
            infernix::TemporarySibling temporary(target);
            write(temporary.path(), "new");
            temporary.publish();
            check(!std::filesystem::exists(temporary.path()), "the published file is renamed");
        }
        check(read(target) == "new", "publishing replaces the target");

        // The longest name the system takes in this folder: 255 characters, and on Windows 259 for the whole path (this
        // program does not ask for long paths, so the system's setting changes nothing here).
        std::size_t longest = 255;
#ifdef _WIN32
        longest = std::min(longest, 258 - std::filesystem::absolute(directory).native().size());
#endif
        const std::filesystem::path deep = directory / std::string(longest, 'n');
        write(deep, "old");
        check(read(deep) == "old", "the longest name does not open");
        std::string prefix;
        {
            infernix::TemporarySibling temporary(deep);
            const std::string name = temporary.path().filename().string();
            prefix                 = name.substr(0, name.find('.') + 1);
            check(prefix.starts_with("infernix-") && name == prefix + std::to_string(own_pid()) + "-0.tmp",
                  "a target too long to add to has the shorter temporary name: " + name);
            write(temporary.path(), "new");
            temporary.publish();
        }
        check(read(deep) == "new", "a target too long to add to is replaced");
        write(directory / (prefix + "2147483600-0.tmp"), "stale");
        write(directory / "infernix-0.2147483600-0.tmp", "other");
        { const infernix::TemporarySibling temporary(deep); }
        check(!std::filesystem::exists(directory / (prefix + "2147483600-0.tmp")), "a dead process's shorter name is removed");
        check(read(directory / "infernix-0.2147483600-0.tmp") == "other", "another target's shorter name is kept");
        check(infernix::path_length_note(deep).empty(), "a path that opens has no note");
#ifdef _WIN32
        // Past the limit nothing can stand at the target: the message says how long it is and what allows it.
        const std::filesystem::path beyond = directory / std::string(longest + 5, 'n');
        const std::string length           = std::to_string(std::filesystem::absolute(beyond).native().size());
        std::string message;
        try {
            infernix::TemporarySibling temporary(beyond);
            temporary.publish();
        } catch (const std::system_error& error) { message = error.what(); }
        check(message.find(length + " characters") != std::string::npos && message.find("LongPathsEnabled") != std::string::npos,
              "a path past the limit is refused without its length: " + message);
#endif

        // A directory that does not exist: the constructor throws and creates nothing.
        bool threw = false;
        try {
            infernix::TemporarySibling missing(directory / "absent" / "state");
        } catch (const std::system_error&) { threw = true; }
        check(threw, "a missing directory throws std::system_error");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    if (failures != 0) { return 1; }
    std::printf("temporary_sibling: all checks passed\n");
    return 0;
}
