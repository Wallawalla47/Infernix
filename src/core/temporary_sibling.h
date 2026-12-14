#pragma once

#include <filesystem>
#include <system_error>

namespace infernix {

// A file written beside `target` and then renamed over it, so a reader finds the old file or the whole new one
// (candidates RX-91). Its name, `<target>.<pid>-<n>.tmp`, is one this object creates exclusively (the next n on a
// clash), so no file it did not create is opened, truncated or removed: a file the user keeps at `<target>.tmp`, or
// another job's, stays. The destructor removes the file unless publish() renamed it.
//
// A process that ends inside a save leaves its file. The constructor first removes such files of this target: names
// of this pattern whose process no longer runs (one that still runs, this one included, may be writing its own).
class TemporarySibling {
public:
    // Throws std::system_error when the file cannot be created. `mode` is the POSIX creation mode (umask applies).
    explicit TemporarySibling(const std::filesystem::path& target, unsigned mode = 0666);
    ~TemporarySibling();

    TemporarySibling(const TemporarySibling&)            = delete;
    TemporarySibling& operator=(const TemporarySibling&) = delete;

    // The file, created empty.
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    // Renames the file over the target (std::filesystem::rename, so an existing target is replaced). On success the
    // file is the target's and this object no longer removes it; on failure it stays this object's.
    void publish();
    [[nodiscard]] bool publish(std::error_code& error) noexcept;

private:
    std::filesystem::path target_;
    std::filesystem::path path_;
    bool owned_ = false;
};

} // namespace infernix
