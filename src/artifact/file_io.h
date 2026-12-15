#pragma once

#include "core/file_identity.h"
#include "core/read_only_file.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace infernix::artifact {

// Direct reads require aligned offsets and buffers. A short final direct block is allowed;
// read_exact always requires the complete requested byte range. On a POSIX filesystem that refuses
// O_DIRECT (tmpfs, 9p, some FUSE mounts), direct reads go through the page cache, with the same
// alignment rules.
class InputFile {
public:
    explicit InputFile(std::filesystem::path path);
    ~InputFile();
    InputFile(const InputFile&)            = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    // The identity of the file this handle opened, taken from the handle at open.
    [[nodiscard]] const FileIdentity& identity() const noexcept { return identity_; }

    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;

private:
    std::filesystem::path path_;
#ifdef _WIN32
    infernix::ReadOnlyFile file_;
#else
    int fd_                = -1;
    mutable int direct_fd_ = -1;
#endif
    std::uint64_t bytes_   = 0;
    FileIdentity identity_;
};

} // namespace infernix::artifact
