#include "launcher/event_log.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <utility>
#include <ctime>

namespace infernix::launcher {
namespace {

std::string upper(std::string text) {
    for (char& c : text) {
        if (c >= 'a' && c <= 'z') { c = static_cast<char>(c - 'a' + 'A'); }
    }
    return text;
}

// FILE -> FILE.1 -> ... -> FILE.keep; the oldest is deleted once the others have moved. False, with every segment
// kept, when one cannot be moved (a program holding it open without sharing delete, a tail tool say).
bool rotate(const std::filesystem::path& path, int keep) {
    std::error_code code;
    const auto numbered = [&](int index) {
        std::filesystem::path name = path;
        name += "." + std::to_string(index);
        return name;
    };
    std::filesystem::path moving = path;
    moving += ".rotating";
    // Publishes `staged` as FILE.1. Only the segments below the first free number move up, into it; with all in use
    // the oldest goes to FILE.keep+1 and is deleted only when the rest is in place. A step that fails is undone, so a
    // chain that cannot move stays as it was; one an interruption left has a free number, which the next try fills.
    const auto publish = [&](const std::filesystem::path& staged) {
        std::error_code failure;
        int gap = 1;
        while (gap <= keep + 1 && std::filesystem::exists(numbered(gap), failure)) { ++gap; }
        if (failure) { return false; }
        if (gap > keep + 1) { // left by an interruption just before the oldest was deleted
            std::filesystem::remove(numbered(keep + 1), failure);
            if (failure) { return false; }
            gap = keep + 1;
        }
        // The segments from `lowest` up to the free number had moved one up.
        const auto undo = [&](int lowest) {
            std::error_code ignored;
            for (int index = lowest; index < gap; ++index) {
                std::filesystem::rename(numbered(index + 1), numbered(index), ignored);
            }
        };
        for (int index = gap - 1; index >= 1; --index) {
            std::filesystem::rename(numbered(index), numbered(index + 1), failure);
            if (failure) {
                undo(index + 1);
                return false;
            }
        }
        std::filesystem::rename(staged, numbered(1), failure);
        if (failure) {
            undo(1);
            return false;
        }
        if (gap == keep + 1) { std::filesystem::remove(numbered(keep + 1), failure); } // if not now, at the next one
        return true;
    };
    // A staged file left by an interrupted rotation is history too: it goes into the chain before this one, never
    // replaced by it.
    if (std::filesystem::exists(moving, code) && !publish(moving)) { return false; }
    std::filesystem::rename(path, moving, code);
    if (code) { return false; }
    if (!publish(moving)) {
        // Put the active file back (nothing has been written to it meanwhile): its records stay readable in place and
        // the next rotation tries again.
        std::filesystem::rename(moving, path, code);
        return false;
    }
    return true;
}

// What may wait to be written.
constexpr std::size_t kPendingEvents = 20000, kPendingEventBytes = 16u << 20, kPendingRequests = 1000, kPendingRequestBytes = 64u << 20;

// The oldest of the queued lines beyond the bounds go; the newest stays, however long it is.
void keep_newest(std::vector<std::string>& lines, const std::size_t max_lines, const std::size_t max_bytes) {
    std::size_t bytes = 0;
    std::size_t first = lines.size();
    while (first > 0 && (first == lines.size() || (lines.size() - first < max_lines && bytes + lines[first - 1].size() <= max_bytes))) {
        --first;
        bytes += lines[first].size();
    }
    if (first != 0) { lines.erase(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(first)); }
}

} // namespace

std::string one_line(std::string text) {
    std::size_t out = 0;
    for (std::size_t at = 0; at < text.size(); ++at) {
        const auto byte = static_cast<unsigned char>(text[at]);
        const auto next = at + 1 < text.size() ? static_cast<unsigned char>(text[at + 1]) : 0U;
        if (byte < 0x20 || byte == 0x7F) {
            text[out++] = ' ';
        } else if (byte == 0xC2 && next >= 0x80 && next <= 0x9F) {
            text[out++] = ' ';
            ++at;
        } else {
            text[out++] = text[at];
        }
    }
    text.resize(out);
    return text;
}

Json to_json(const EventRecord& record) {
    return {{"seq", record.seq},           {"t", record.t},           {"level", record.level},
            {"category", record.category}, {"message", record.message}, {"fields", record.fields}};
}

std::string format_event_line(const EventRecord& record) {
    const std::time_t seconds = static_cast<std::time_t>(record.t / 1000);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", &local);
    char head[96];
    std::snprintf(head, sizeof(head), "%s.%03d  %-5s  %-8s  ", stamp, static_cast<int>(record.t % 1000),
                  upper(record.level).c_str(), record.category.c_str());
    return one_line(head + record.message); // one record, one line
}

EventLog::EventLog(std::filesystem::path dir) {
    std::string ignored;
    set_dir(dir, ignored);
}

EventLog::~EventLog() {
    std::lock_guard files(file_mutex_);
    set_listener(nullptr); // what it tells may be gone by now
    // The last try does not wait out a retry delay.
    events_.failed = requests_.failed = false;
    for (Backlog& old : backlogs_) { old.events.failed = old.requests.failed = false; }
    write_pending_locked();
    if (backlogs_.empty()) { return; }
    for (const Backlog& old : backlogs_) {
        add("warn", "launcher", std::to_string(old.event_lines.size() + old.request_lines.size()) +
                                    " log lines for " + path_utf8(old.dir) + " could not be written there and are dropped");
    }
    write_pending_locked();
}

bool EventLog::set_dir(const std::filesystem::path& dir, std::string& error) {
    std::string dropped;
    bool opened = false;
    {
        std::lock_guard files(file_mutex_);
        write_backlogs_locked();
        std::vector<std::string> events;
        std::vector<std::string> requests;
        {
            std::lock_guard lock(mutex_); // one hold: every record is for one folder, the old or the new
            events.swap(pending_events_);
            requests.swap(pending_requests_);
            dir_ = dir;
        }
        // The lines logged so far go where they were logged.
        write_lines(events_, file_dir_ / kEventsFile, kEventsLimit, events);
        write_lines(requests_, file_dir_ / kRequestsFile, kRequestsLimit, requests);
        const bool moved = dir != file_dir_;
        if (moved && (!events.empty() || !requests.empty())) {
            backlogs_.push_back(
                Backlog{file_dir_, std::move(events_), std::move(requests_), std::move(events), std::move(requests)});
            if (backlogs_.size() > kBacklogs) {
                const Backlog& oldest = backlogs_.front();
                dropped = std::to_string(oldest.event_lines.size() + oldest.request_lines.size()) + " log lines for " +
                          path_utf8(oldest.dir) + " could not be written there and are dropped";
                backlogs_.pop_front();
            }
        } else if (!moved) {
            requeue_locked(events, requests);
        }
        events_   = File{};
        requests_ = File{};
        // Back in a folder that has lines waiting: they go ahead of the new ones.
        const auto waiting =
            std::find_if(backlogs_.begin(), backlogs_.end(), [&](const Backlog& old) { return old.dir == dir; });
        if (waiting != backlogs_.end()) {
            requeue_locked(waiting->event_lines, waiting->request_lines);
            backlogs_.erase(waiting);
        }
        file_dir_ = dir;
        opened    = open_locked(error);
    }
    if (!dropped.empty()) { add("warn", "launcher", std::move(dropped)); }
    return opened;
}

bool EventLog::open_locked(std::string& error) {
    std::error_code code;
    std::filesystem::create_directories(file_dir_, code);
    if (code || !std::filesystem::is_directory(file_dir_, code)) {
        error          = "cannot create " + path_utf8(file_dir_) + (code ? ": " + error_text(code) : std::string());
        events_.failed = requests_.failed = true;
        return false;
    }
    // Open the events file now, so an unwritable folder shows at once.
    events_.stream.open(file_dir_ / kEventsFile, std::ios::binary | std::ios::app);
    if (!events_.stream) {
        error          = "cannot write " + path_utf8(file_dir_ / kEventsFile);
        events_.failed = true;
        return false;
    }
    events_.bytes = static_cast<std::uint64_t>(std::filesystem::file_size(file_dir_ / kEventsFile, code));
    return true;
}

void EventLog::write_files() {
    std::lock_guard files(file_mutex_);
    write_pending_locked();
}

void EventLog::write_pending_locked() {
    write_backlogs_locked();
    std::vector<std::string> events;
    std::vector<std::string> requests;
    {
        std::lock_guard lock(mutex_);
        events.swap(pending_events_);
        requests.swap(pending_requests_);
    }
    write_lines(events_, file_dir_ / kEventsFile, kEventsLimit, events);
    write_lines(requests_, file_dir_ / kRequestsFile, kRequestsLimit, requests);
    if (!events.empty() || !requests.empty()) { requeue_locked(events, requests); }
}

void EventLog::write_backlogs_locked() {
    for (auto old = backlogs_.begin(); old != backlogs_.end();) {
        write_lines(old->events, old->dir / kEventsFile, kEventsLimit, old->event_lines);
        write_lines(old->requests, old->dir / kRequestsFile, kRequestsLimit, old->request_lines);
        old = old->event_lines.empty() && old->request_lines.empty() ? backlogs_.erase(old) : std::next(old);
    }
}

// A line the file could not take at all (the folder gone, a full disk, the retry delay) stays, in order, for the next
// pass; a line whose write began and failed may be partly in the file, so it is not repeated.
void EventLog::write_lines(File& file, const std::filesystem::path& path, const std::uint64_t limit,
                           std::vector<std::string>& lines) {
    std::size_t index = 0;
    for (; index < lines.size(); ++index) {
        if (write_locked(file, path, limit, lines[index]) == Write::NotWritten) { break; }
    }
    lines.erase(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(index));
}

void EventLog::requeue_locked(std::vector<std::string>& events, std::vector<std::string>& requests) {
    std::lock_guard lock(mutex_);
    pending_events_.insert(pending_events_.begin(), std::make_move_iterator(events.begin()),
                           std::make_move_iterator(events.end()));
    pending_requests_.insert(pending_requests_.begin(), std::make_move_iterator(requests.begin()),
                             std::make_move_iterator(requests.end()));
    keep_newest(pending_events_, kPendingEvents, kPendingEventBytes);
    keep_newest(pending_requests_, kPendingRequests, kPendingRequestBytes);
}

std::filesystem::path EventLog::dir() const {
    std::lock_guard lock(mutex_);
    return dir_;
}

std::filesystem::path EventLog::events_file() const {
    std::lock_guard lock(mutex_);
    return dir_ / kEventsFile;
}

std::filesystem::path EventLog::requests_file() const {
    std::lock_guard lock(mutex_);
    return dir_ / kRequestsFile;
}

EventLog::Write EventLog::write_locked(File& file, const std::filesystem::path& path, std::uint64_t limit,
                                       const std::string& line) {
    // A file that could not be opened (the folder gone, a full disk) is tried again, at most every few seconds: the
    // lines wait in memory meanwhile, and the file resumes by itself once the folder is back.
    constexpr std::int64_t kRetryMs = 5000;
    if (file.failed) {
        if (std::chrono::steady_clock::now() < file.retry_at) { return Write::NotWritten; }
        file.failed = false;
    }
    if (!file.stream.is_open()) {
        std::error_code code;
        std::filesystem::create_directories(path.parent_path(), code);
        file.stream.clear();
        file.stream.open(path, std::ios::binary | std::ios::app);
        file.bytes = static_cast<std::uint64_t>(std::filesystem::file_size(path, code));
        if (!file.stream) {
            file.stream.close();
            file.failed   = true;
            file.retry_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(kRetryMs);
            return Write::NotWritten;
        }
    }
    if (file.bytes > 0 && file.bytes + line.size() + 1 > limit && file.bytes >= file.rotate_at) {
        file.stream.close();
        // A file that cannot be moved keeps its records and grows; a later line tries again.
        if (rotate(path, kKeep)) {
            file.bytes     = 0;
            file.rotate_at = 0;
        } else {
            file.rotate_at = file.bytes + limit / 16;
        }
        file.stream.clear();
        file.stream.open(path, std::ios::binary | std::ios::app);
        if (!file.stream) {
            file.stream.close();
            file.failed   = true;
            file.retry_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(kRetryMs);
            return Write::NotWritten;
        }
    }
    file.stream << line << '\n';
    file.stream.flush();
    if (!file.stream) {
        // The write failed (a full disk): the stream stays failed even after space returns, so close it; the next
        // record opens it again (and the file's size is read again then).
        file.stream.close();
        file.stream.clear();
        file.failed   = true;
        file.retry_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(kRetryMs);
        return Write::Failed; // possibly partly written: not repeated
    }
    file.bytes += line.size() + 1;
    return Write::Written;
}

void EventLog::add(std::string level, std::string category, std::string message, Json fields) {
    EventRecord record;
    Listener listener;
    {
        std::lock_guard lock(mutex_);
        record.seq      = next_seq_++;
        record.t        = now_ms();
        record.level    = std::move(level);
        record.category = std::move(category);
        record.message  = std::move(message);
        record.fields   = std::move(fields);
        pending_events_.push_back(format_event_line(record));
        // While a write stands, the lines wait here: no more than a failed batch may keep.
        if (pending_events_.size() > kPendingEvents + kPendingEvents / 8) { keep_newest(pending_events_, kPendingEvents, kPendingEventBytes); }
        records_.push_back(record);
        while (records_.size() > kMemory) { records_.pop_front(); }
        listener = listener_;
    }
    if (listener) { listener(record); }
}

void EventLog::add_request_body(const Json& record) {
    std::string line = record.dump(-1, ' ', false, Json::error_handler_t::replace);
    std::lock_guard lock(mutex_);
    pending_requests_.push_back(std::move(line));
    keep_newest(pending_requests_, kPendingRequests, kPendingRequestBytes);
}

Json EventLog::page(std::uint64_t after, std::size_t limit) const {
    std::lock_guard lock(mutex_);
    Json lines = Json::array();
    auto it    = std::upper_bound(records_.begin(), records_.end(), after,
                                  [](std::uint64_t seq, const EventRecord& r) { return seq < r.seq; });
    if (after == 0 && static_cast<std::size_t>(records_.end() - it) > limit) {
        it = records_.end() - static_cast<std::ptrdiff_t>(limit);
    }
    for (; it != records_.end() && lines.size() < limit; ++it) { lines.push_back(to_json(*it)); }
    return {{"lines", lines},
            {"first_seq", records_.empty() ? 0 : records_.front().seq},
            {"last_seq", records_.empty() ? 0 : records_.back().seq}};
}

void EventLog::set_listener(Listener listener) {
    std::lock_guard lock(mutex_);
    listener_ = std::move(listener);
}

} // namespace infernix::launcher
