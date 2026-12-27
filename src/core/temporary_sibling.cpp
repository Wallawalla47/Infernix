#include "core/temporary_sibling.h"

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <signal.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

#include <charconv>
#include <cstdint>
#include <mutex>
#include <set>
#include <string>
#include <string_view>

namespace infernix {
namespace {

unsigned long current_process() noexcept {
#ifdef _WIN32
    return static_cast<unsigned long>(::GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

// Whether a process of this id runs (true when that cannot be told: its file then stays).
bool process_runs(unsigned long pid) noexcept {
#ifdef _WIN32
    HANDLE process = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (process == nullptr) { return ::GetLastError() != ERROR_INVALID_PARAMETER; }
    // STILL_ACTIVE, or a code that cannot be read: running (a process that exited with 259 keeps its file).
    DWORD code      = 0;
    const bool runs = ::GetExitCodeProcess(process, &code) == 0 || code == STILL_ACTIVE;
    ::CloseHandle(process);
    return runs;
#else
    if (pid == 0 || pid > static_cast<unsigned long>(INT32_MAX)) { return false; }
    return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

// The process id of `name` when it is `<prefix><pid>-<n>.tmp`. Native names (wide on Windows): converting a name
// outside the ANSI code page to a narrow string throws there, and any file may sit in the directory.
using NativeView = std::basic_string_view<std::filesystem::path::value_type>;
bool parse_name(NativeView name, NativeView prefix, unsigned long& pid) noexcept {
    constexpr std::filesystem::path::value_type kSuffix[] = {'.', 't', 'm', 'p'};
    constexpr std::size_t kSuffixSize                       = 4;
    if (name.size() <= prefix.size() + kSuffixSize || name.substr(0, prefix.size()) != prefix ||
        name.substr(name.size() - kSuffixSize) != NativeView(kSuffix, kSuffixSize)) {
        return false;
    }
    const NativeView middle = name.substr(prefix.size(), name.size() - prefix.size() - kSuffixSize);
    const std::size_t dash  = middle.find('-');
    if (dash == NativeView::npos || dash == 0 || dash + 1 == middle.size() || dash > 10) { return false; }
    char digits[11] = {};
    for (std::size_t i = 0; i < middle.size(); ++i) {
        if (i == dash) { continue; }
        if (middle[i] < '0' || middle[i] > '9') { return false; }
        if (i < dash) { digits[i] = static_cast<char>(middle[i]); }
    }
    const auto parsed = std::from_chars(digits, digits + dash, pid);
    return parsed.ec == std::errc{};
}

// The files that objects of this process hold, by their full paths: a target may be named in more than one way. The mutex is
// also held from a sweep to the entry of the file it makes room for, so that no other thread's new file is swept.
struct Held {
    std::mutex mutex;
    std::set<std::filesystem::path> files;
};
Held& held() {
    static Held* const instance = new Held; // outlives every object, a static one's too
    return *instance;
}

// The path as every spelling of it comes out; empty when that cannot be told.
std::filesystem::path full_path(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::path full = std::filesystem::weakly_canonical(path, error);
    return error ? std::filesystem::path() : full;
}

// `infernix-<8 hex digits>.`: the FNV-1a hash of the target's name stands for a name too long to add to.
std::filesystem::path::string_type hashed_prefix(NativeView target) {
    using Char         = std::filesystem::path::value_type;
    std::uint32_t hash = 2166136261U;
    for (const Char c : target) { hash = (hash ^ (static_cast<std::uint32_t>(c) & 0xFFFFU)) * 16777619U; }
    std::filesystem::path::string_type prefix;
    for (const char c : std::string_view("infernix-")) { prefix += static_cast<Char>(c); }
    for (int shift = 28; shift >= 0; shift -= 4) { prefix += static_cast<Char>("0123456789abcdef"[(hash >> shift) & 15U]); }
    prefix += static_cast<Char>('.');
    return prefix;
}

#ifdef _WIN32
// The whole path's length where Windows refuses it without the long path setting (MAX_PATH counts the end's zero), else 0.
std::size_t over_length(const std::filesystem::path& path) {
    std::error_code error;
    const std::size_t length = std::filesystem::absolute(path, error).native().size();
    return !error && length >= MAX_PATH ? length : 0;
}
#endif

// Whether creating `path` failed for its length.
bool too_long([[maybe_unused]] const std::filesystem::path& path, [[maybe_unused]] const std::error_code& error) {
#ifdef _WIN32
    return over_length(path) != 0;
#else
    return error == std::errc::filename_too_long;
#endif
}

// Creates `path` exclusively; false when it exists, or with `error` set on any other failure.
bool create_exclusive(const std::filesystem::path& path, [[maybe_unused]] unsigned mode, std::error_code& error) {
#ifdef _WIN32
    // Not content-indexed, as DirectScratchFile creates its files (a prefix cache save opens this one, existing, and
    // its attributes stay).
    HANDLE file = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NOT_CONTENT_INDEXED,
                                nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        const DWORD code = ::GetLastError();
        if (code != ERROR_FILE_EXISTS && code != ERROR_ALREADY_EXISTS) {
            error = std::error_code(static_cast<int>(code), std::system_category());
        }
        return false;
    }
    ::CloseHandle(file);
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, static_cast<mode_t>(mode));
    if (fd < 0) {
        if (errno != EEXIST) { error = std::error_code(errno, std::generic_category()); }
        return false;
    }
    ::close(fd);
#endif
    return true;
}

} // namespace

TemporarySibling::TemporarySibling(const std::filesystem::path& target, unsigned mode) : target_(target) {
    const std::filesystem::path directory = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    using String        = std::filesystem::path::string_type;
    const String named  = target.filename().native() + static_cast<std::filesystem::path::value_type>('.');
    const String hashed = hashed_prefix(target.filename().native());
    // Files earlier processes left in a save (they ended inside it).
    const std::lock_guard lock(held().mutex);
    const auto abandoned = [](const std::filesystem::path& file, unsigned long pid) {
        if (pid != current_process()) { return !process_runs(pid); }
        const std::filesystem::path full = full_path(file);
        return !full.empty() && !held().files.contains(full);
    };
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
        unsigned long pid = 0;
        std::error_code ignored;
        // Only a regular file is a leftover: this helper creates no other kind (an empty folder of that name is not
        // its own, DR-586).
        const std::filesystem::path name = it->path().filename();
        if ((parse_name(name.native(), named, pid) || parse_name(name.native(), hashed, pid)) &&
            it->is_regular_file(ignored) && abandoned(it->path(), pid)) {
            std::filesystem::remove(it->path(), ignored);
        }
    }
    for (const String* prefix : {&named, &hashed}) {
        for (std::uint32_t n = 0; n < 1024; ++n) {
            std::filesystem::path name(*prefix);
            name += std::to_string(current_process()) + "-" + std::to_string(n) + ".tmp";
            std::filesystem::path candidate = directory / name;
            std::error_code failure;
            if (create_exclusive(candidate, mode, failure)) {
                path_  = std::move(candidate);
                owned_ = true;
                full_  = full_path(path_);
                if (!full_.empty()) { held().files.insert(full_); }
                return;
            }
            if (!failure) { continue; } // taken: the next n
            if (prefix == &named && too_long(candidate, failure)) { break; }
            throw std::system_error(failure, "creating " + candidate.string() + path_length_note(candidate));
        }
    }
    throw std::system_error(std::make_error_code(std::errc::file_exists), "no free temporary name beside " + target.string());
}

TemporarySibling::~TemporarySibling() {
    if (owned_) {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
        release();
    }
}

void TemporarySibling::release() noexcept {
    try {
        const std::lock_guard lock(held().mutex);
        held().files.erase(full_);
    } catch (...) {} // the name stays known: a later file of that name would be kept
}

bool TemporarySibling::publish(std::error_code& error) noexcept {
    error.clear();
    std::filesystem::rename(path_, target_, error);
    if (error) { return false; }
    owned_ = false;
    release();
    return true;
}

void TemporarySibling::publish() {
    std::error_code error;
    if (!publish(error)) {
        throw std::filesystem::filesystem_error("replacing " + target_.string() + path_length_note(target_), path_, target_,
                                                error);
    }
}

std::string path_length_note([[maybe_unused]] const std::filesystem::path& path) {
#ifdef _WIN32
    if (const std::size_t length = over_length(path); length != 0) {
        return " (a path of " + std::to_string(length) + " characters; Windows takes at most " + std::to_string(MAX_PATH - 1) +
               " unless its LongPathsEnabled setting is on)";
    }
#endif
    return {};
}

} // namespace infernix
