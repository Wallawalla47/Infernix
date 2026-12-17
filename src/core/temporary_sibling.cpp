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

// Creates `path` exclusively; false when it exists, throws on any other failure.
bool create_exclusive(const std::filesystem::path& path, [[maybe_unused]] unsigned mode) {
#ifdef _WIN32
    // Not content-indexed, as DirectScratchFile creates its files (a prefix cache save opens this one, existing, and
    // its attributes stay).
    HANDLE file = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NOT_CONTENT_INDEXED,
                                nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        const DWORD code = ::GetLastError();
        if (code == ERROR_FILE_EXISTS || code == ERROR_ALREADY_EXISTS) { return false; }
        throw std::system_error(static_cast<int>(code), std::system_category(), "creating " + path.string());
    }
    ::CloseHandle(file);
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, static_cast<mode_t>(mode));
    if (fd < 0) {
        if (errno == EEXIST) { return false; }
        throw std::system_error(errno, std::generic_category(), "creating " + path.string());
    }
    ::close(fd);
#endif
    return true;
}

} // namespace

TemporarySibling::TemporarySibling(const std::filesystem::path& target, unsigned mode) : target_(target) {
    const std::filesystem::path directory = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    std::filesystem::path::string_type prefix = target.filename().native();
    prefix += static_cast<std::filesystem::path::value_type>('.');
    // Files earlier processes left in a save (they ended inside it).
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
        unsigned long pid = 0;
        std::error_code ignored;
        // Only a regular file is a leftover: this helper creates no other kind (an empty folder of that name is not
        // its own, DR-586).
        if (parse_name(it->path().filename().native(), prefix, pid) && it->is_regular_file(ignored) && !process_runs(pid)) {
            std::filesystem::remove(it->path(), ignored);
        }
    }
    for (std::uint32_t n = 0;; ++n) {
        std::filesystem::path name(prefix);
        name += std::to_string(current_process()) + "-" + std::to_string(n) + ".tmp";
        std::filesystem::path candidate = directory / name;
        if (create_exclusive(candidate, mode)) {
            path_  = std::move(candidate);
            owned_ = true;
            return;
        }
        if (n == 1023) {
            throw std::system_error(std::make_error_code(std::errc::file_exists),
                                    "no free temporary name beside " + target.string());
        }
    }
}

TemporarySibling::~TemporarySibling() {
    if (owned_) {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
}

bool TemporarySibling::publish(std::error_code& error) noexcept {
    error.clear();
    std::filesystem::rename(path_, target_, error);
    if (error) { return false; }
    owned_ = false;
    return true;
}

void TemporarySibling::publish() {
    std::error_code error;
    if (!publish(error)) {
        throw std::filesystem::filesystem_error("replacing " + target_.string(), path_, target_, error);
    }
}

} // namespace infernix
