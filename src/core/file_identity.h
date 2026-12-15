#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace infernix {

// A file as the filesystem identifies it, read from an open handle: its volume and file index (device and
// inode), size and last write time. A file renamed over a path, or rewritten in place, has another identity.
// A reader that validated a file records it; every later reader of that file compares the identity of the
// handle it opened, so offsets validated on one file are never read from another.
struct FileIdentity {
    std::uint64_t volume  = 0;
    std::uint64_t index   = 0;
    std::uint64_t bytes   = 0;
    std::int64_t modified = 0;
    bool operator==(const FileIdentity&) const = default;
};

#ifdef _WIN32
// The identity of the file `handle` refers to (throws std::runtime_error naming `path` on failure).
inline FileIdentity file_identity_of(HANDLE handle, const std::filesystem::path& path) {
    BY_HANDLE_FILE_INFORMATION info{};
    if (::GetFileInformationByHandle(handle, &info) == 0) {
        throw std::runtime_error(path.string() + ": cannot identify the opened file");
    }
    FileIdentity identity;
    identity.volume = info.dwVolumeSerialNumber;
    identity.index  = (static_cast<std::uint64_t>(info.nFileIndexHigh) << 32U) | info.nFileIndexLow;
    identity.bytes  = (static_cast<std::uint64_t>(info.nFileSizeHigh) << 32U) | info.nFileSizeLow;
    identity.modified = static_cast<std::int64_t>((static_cast<std::uint64_t>(info.ftLastWriteTime.dwHighDateTime) << 32U) |
                                                  info.ftLastWriteTime.dwLowDateTime);
    return identity;
}
#else
inline FileIdentity file_identity_of(int fd, const std::filesystem::path& path) {
    struct stat status {};
    if (::fstat(fd, &status) != 0) { throw std::runtime_error(path.string() + ": cannot identify the opened file"); }
    FileIdentity identity;
    identity.volume   = static_cast<std::uint64_t>(status.st_dev);
    identity.index    = static_cast<std::uint64_t>(status.st_ino);
    identity.bytes    = static_cast<std::uint64_t>(status.st_size);
    identity.modified = static_cast<std::int64_t>(status.st_mtim.tv_sec) * 1'000'000'000LL + status.st_mtim.tv_nsec;
    return identity;
}
#endif

// Throws std::runtime_error naming `path` when the opened file is not the one whose identity was recorded.
inline void require_same_file(const FileIdentity& opened, const FileIdentity& expected, const std::filesystem::path& path) {
    if (opened != expected) {
        throw std::runtime_error(path.string() + ": the file was replaced or modified after the artifact was validated");
    }
}

} // namespace infernix
