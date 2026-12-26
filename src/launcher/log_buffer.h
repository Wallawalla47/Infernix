#pragma once

// The console log shown on the dashboard: infernix-serve's output split into records (its
// `YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message` lines parsed, other lines kept as raw), interleaved with
// the launcher's own records, in a bounded ring with increasing sequence numbers. Each server
// instance's output is also written to `serve-<time>-<run>-<model>.log` in the server-log folder: the
// reader only queues it, and write_files() (one writer thread) writes it, so a slow disk never holds
// up the server's output pipe.

#include "launcher/util.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

struct LogRecord {
    std::uint64_t seq      = 0;
    std::uint32_t instance = 0;
    std::int64_t t         = 0;
    std::string level; // trace debug info warn error critical raw
    std::string source; // server | launcher
    std::string text;
};

[[nodiscard]] Json to_json(const LogRecord& record);

// One serve record parsed (exposed for tests): level and message, with the timestamp as Unix ms
// (local time); nullopt when the line has no record prefix.
struct ParsedRecord {
    std::int64_t t = 0;
    std::string level;
    std::string message;
};
[[nodiscard]] std::optional<ParsedRecord> parse_serve_record(std::string_view line);

class LogBuffer {
public:
    static constexpr std::size_t kCapacity = 20000;
    using Listener = std::function<void(const std::vector<LogRecord>& records)>;

    explicit LogBuffer(std::filesystem::path log_dir);

    // The folder of the next instances' log files.
    void set_dir(std::filesystem::path log_dir);

    // A new server instance: its log file is opened (and the newest 20 files kept) by the next
    // write_files().
    void begin_instance(std::uint32_t instance, const std::string& label);
    void end_instance();
    // The output so far has no line end and will not get one (an attached server's log file was truncated or replaced):
    // it is kept as a record of its own, and the next output starts a new line.
    void settle_partial();
    // Raw output from the server; complete lines become records.
    void append_output(std::uint32_t instance, std::string_view chunk);
    void add(std::uint32_t instance, std::string level, std::string source, std::string text);
    // Writes the queued log-file output, in order, and flushes the file.
    void write_files();

    [[nodiscard]] Json page(std::uint64_t after, std::size_t limit) const;
    // The newest records of `instance` at `level` or worse, newest last.
    [[nodiscard]] std::vector<LogRecord> recent(std::uint32_t instance, std::size_t count,
                                                bool warnings_only) const;
    void set_listener(Listener listener);

private:
    // One step of the log files, in order: open `open` (closing the previous file), write `data`,
    // then close the file when `close`.
    struct FileWrite {
        std::filesystem::path open;
        std::uint32_t instance = 0; // of `open`
        std::string data;
        bool close = false;
    };
    void push_locked(LogRecord record, std::vector<LogRecord>& emitted);
    void settle_partial_locked(std::vector<LogRecord>& emitted);
    void open_file(std::filesystem::path path, std::uint32_t instance);
    void write_data(const std::string& data); // write_files()'s

    std::filesystem::path log_dir_;
    mutable std::mutex mutex_;
    std::deque<LogRecord> records_;
    std::uint64_t next_seq_ = 1;
    std::string partial_;
    std::uint32_t partial_instance_ = 0;
    std::vector<FileWrite> file_writes_;
    Listener listener_;
    // write_files() only; taken before mutex_, never under it.
    std::mutex file_mutex_;
    std::ofstream file_;
    std::filesystem::path file_path_; // the current instance's file, while its output goes to it
    std::optional<std::chrono::steady_clock::time_point> retry_; // a failed write: when to open it again
    bool said_failed_ = false;        // ...which is in the log already
};

} // namespace infernix::launcher
