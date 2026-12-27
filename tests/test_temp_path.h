#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace infernix::test {

// `name` in the system temp directory, prefixed with this process's id: concurrent test processes
// (CTest -j, other build trees and worktrees running the suite) never share a file.
inline std::filesystem::path unique_temp_path(std::string_view name) {
#ifdef _WIN32
    const long long process = ::_getpid();
#else
    const long long process = static_cast<long long>(::getpid());
#endif
    return std::filesystem::temp_directory_path() /
           ("infernix-" + std::to_string(process) + "-" + std::string(name));
}

// For its life the process has a temp directory of its own inside the system's (temp_directory_path, and what a child process
// inherits), deleted with it: a test program of fixed folder names may run twice at once.
class OwnTempDirectory {
public:
    OwnTempDirectory() : path_(unique_temp_path("test")) {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
        std::filesystem::create_directories(path_);
#ifdef _WIN32
        for (const wchar_t* name : {L"TMP", L"TEMP"}) { (void)::_wputenv_s(name, path_.c_str()); }
#else
        (void)::setenv("TMPDIR", path_.c_str(), 1);
#endif
    }
    ~OwnTempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    OwnTempDirectory(const OwnTempDirectory&)            = delete;
    OwnTempDirectory& operator=(const OwnTempDirectory&) = delete;

private:
    std::filesystem::path path_;
};

// The temporary files a save writes beside `target` before its rename (core/temporary_sibling.h:
// `<target>.<pid>-<n>.tmp`, never `<target>.tmp`).
inline std::vector<std::filesystem::path> temporary_siblings(const std::filesystem::path& target) {
    std::vector<std::filesystem::path> out;
    const std::string prefix = target.filename().string() + ".";
    std::error_code error;
    const std::filesystem::path directory = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
        const std::string name = it->path().filename().string();
        if (name.size() <= prefix.size() + 4 || name.rfind(prefix, 0) != 0 || name.substr(name.size() - 4) != ".tmp") {
            continue;
        }
        const std::string middle = name.substr(prefix.size(), name.size() - prefix.size() - 4);
        if (middle.find('-') != std::string::npos && middle.find_first_not_of("0123456789-") == std::string::npos) {
            out.push_back(it->path());
        }
    }
    return out;
}

} // namespace infernix::test
