#pragma once

#include <filesystem>
#include <string>
#include <system_error>

namespace infernix {

// A file written beside `target` and then renamed over it, so a reader finds the old file or the whole new one
// (candidates RX-91). Its name, `<target>.<pid>-<n>.tmp`, is one this object creates exclusively (the next n on a
// clash), so no file it did not create is opened, truncated or removed: a file the user keeps at `<target>.tmp`, or
// another job's, stays. The destructor removes the file unless publish() renamed it.
//
// Where that name is longer than the system takes and the target's is not (a model deep in a Hugging Face cache on
// Windows: 259 characters for the whole path), it is `infernix-<hash of the target's name>.<pid>-<n>.tmp`.
//
// A process that ends inside a save leaves its file. The constructor first removes such files of this target: names
// of these patterns whose process no longer runs (one that still runs may be writing its own). This process knows its own:
// a file with its id that no object here holds is an earlier process's of the same id, as in a container, whose server is
// process 1 at every start (IC-D346).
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
    void release() noexcept; // this object's file is no longer one of the process's

    std::filesystem::path path_;
    std::filesystem::path full_; // path_ as the process's files are known by
    bool owned_ = false;
};

// What a message about a file that could not be opened or replaced adds when its path is longer than Windows takes
// without its long path setting (the system's own text is "cannot find the path specified"): the length and the setting.
// Empty otherwise, and elsewhere.
[[nodiscard]] std::string path_length_note(const std::filesystem::path& path);

} // namespace infernix
