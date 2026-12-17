// An exclusive writer lock on a file, for tools whose output files must not be written by two runs at once. Kept apart
// from bench_io.h because it includes the OS headers.
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace bench_io {

// An exclusive advisory lock on a file, held until destruction or process exit (a crashed process releases it):
// a second holder, in this or another process, is refused with std::runtime_error.
class ExclusiveFile {
public:
    explicit ExclusiveFile(const std::filesystem::path& path) {
#if defined(_WIN32)
        handle_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(path.string() + " is locked: another run writes the same output");
        }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd_ < 0 || ::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            if (fd_ >= 0) { ::close(fd_); }
            throw std::runtime_error(path.string() + " is locked: another run writes the same output");
        }
#endif
    }
    ExclusiveFile(const ExclusiveFile&)            = delete;
    ExclusiveFile& operator=(const ExclusiveFile&) = delete;
    ~ExclusiveFile() {
#if defined(_WIN32)
        CloseHandle(handle_);
#else
        ::close(fd_);
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

} // namespace bench_io
