#include "launcher/downloads.h"

#include "launcher/sha256.h"

#include <curl/curl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <random>
#include <set>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace infernix::launcher {
namespace {

constexpr std::uint64_t kChunkBytes = 64ull << 20;
constexpr int kAttempts             = 6;
constexpr std::chrono::seconds kOutage = std::chrono::hours(1);

std::string new_id() {
    std::random_device device;
    std::mt19937_64 generator(device() ^ static_cast<std::uint64_t>(now_ms()));
    const std::uint64_t value = generator();
    return hex_string(reinterpret_cast<const std::uint8_t*>(&value), sizeof(value));
}

// A file written at positions by several connections at once.
class PartFile {
public:
    explicit PartFile(const std::filesystem::path& path) {
#ifdef _WIN32
        handle_ = CreateFileW(path.wstring().c_str(), GENERIC_WRITE | GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) { handle_ = nullptr; }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
#endif
    }
    ~PartFile() {
#ifdef _WIN32
        if (handle_ != nullptr) { CloseHandle(handle_); }
#else
        if (fd_ >= 0) { ::close(fd_); }
#endif
    }
    PartFile(const PartFile&)            = delete;
    PartFile& operator=(const PartFile&) = delete;

    [[nodiscard]] bool ok() const {
#ifdef _WIN32
        return handle_ != nullptr;
#else
        return fd_ >= 0;
#endif
    }

    // Sizes the file. On NTFS it is made sparse first, so writes far into it do not zero-fill
    // the gap before them.
    bool resize(std::uint64_t size) {
#ifdef _WIN32
        DWORD returned = 0;
        DeviceIoControl(handle_, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr);
        FILE_END_OF_FILE_INFO end{};
        end.EndOfFile.QuadPart = static_cast<LONGLONG>(size);
        return SetFileInformationByHandle(handle_, FileEndOfFileInfo, &end, sizeof(end)) != 0;
#else
        return ::ftruncate(fd_, static_cast<off_t>(size)) == 0;
#endif
    }

    bool write(std::uint64_t offset, const char* data, std::size_t size) {
        while (size > 0) {
#ifdef _WIN32
            OVERLAPPED position{};
            position.Offset     = static_cast<DWORD>(offset);
            position.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD written       = 0;
            const DWORD take    = static_cast<DWORD>(std::min<std::size_t>(size, 1u << 30));
            if (!WriteFile(handle_, data, take, &written, &position) || written == 0) {
                const DWORD code = GetLastError();
                full_            = full_ || code == ERROR_DISK_FULL || code == ERROR_HANDLE_DISK_FULL || code == ERROR_DISK_QUOTA_EXCEEDED;
                return false;
            }
#else
            const ssize_t written = ::pwrite(fd_, data, size, static_cast<off_t>(offset));
            if (written <= 0) {
                full_ = full_ || errno == ENOSPC || errno == EDQUOT;
                return false;
            }
#endif
            offset += static_cast<std::uint64_t>(written);
            data += written;
            size -= static_cast<std::size_t>(written);
        }
        return true;
    }

    // Whether a write failed because the disk, or the user's part of it, is full.
    [[nodiscard]] bool full() const noexcept { return full_; }

    // What is written so far, on the disk.
    bool flush() {
#ifdef _WIN32
        return FlushFileBuffers(handle_) != 0;
#else
        return ::fsync(fd_) == 0;
#endif
    }

    // Once every range is written the file needs no sparse flag. False when the final flush to the disk failed.
    bool finish() {
#ifdef _WIN32
        FILE_SET_SPARSE_BUFFER clear{};
        clear.SetSparse = FALSE;
        DWORD returned  = 0;
        DeviceIoControl(handle_, FSCTL_SET_SPARSE, &clear, sizeof(clear), nullptr, 0, &returned, nullptr);
        return FlushFileBuffers(handle_) != 0;
#else
        return ::fsync(fd_) == 0;
#endif
    }

private:
    std::atomic<bool> full_{false};
#ifdef _WIN32
    HANDLE handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace

std::optional<std::chrono::seconds> DownloadRetries::after(bool unreachable, std::chrono::steady_clock::time_point now) noexcept {
    if (unreachable && outages_ == 0) { out_since_ = now; }
    outages_ = unreachable ? outages_ + 1 : 0;
    answers_ += unreachable ? 0 : 1;
    if (unreachable ? now - out_since_ >= kOutage : answers_ >= kAttempts) { return std::nullopt; }
    return std::chrono::seconds(1LL << std::clamp(unreachable ? outages_ : answers_, 1, kAttempts - 1));
}

namespace {

struct ChunkTransfer {
    PartFile* file           = nullptr;
    DownloadFile* progress   = nullptr;
    std::uint64_t offset     = 0;
    std::uint64_t expected   = 0;
    std::uint64_t written    = 0;
    bool whole_file          = false;
    bool status_checked      = false;
    bool bad_status          = false;
    bool write_failed        = false;
    const std::atomic<bool>* interrupt = nullptr;
    const std::atomic<bool>* abort     = nullptr;
    CURL* curl               = nullptr;
};

size_t write_chunk(char* data, size_t size, size_t count, void* user) {
    auto* transfer    = static_cast<ChunkTransfer*>(user);
    const size_t bytes = size * count;
    if (!transfer->status_checked) {
        long status = 0;
        curl_easy_getinfo(transfer->curl, CURLINFO_RESPONSE_CODE, &status);
        transfer->status_checked = true;
        // A range answers 206; only a request for the whole file may answer 200.
        transfer->bad_status = !(status == 206 || (status == 200 && transfer->whole_file));
    }
    if (transfer->bad_status || transfer->written + bytes > transfer->expected) { return 0; }
    if (!transfer->file->write(transfer->offset + transfer->written, data, bytes)) {
        transfer->write_failed = true;
        return 0;
    }
    transfer->written += bytes;
    transfer->progress->done += bytes;
    return bytes;
}

int transfer_progress(void* user, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    const auto* transfer = static_cast<const ChunkTransfer*>(user);
    return transfer->interrupt->load() || transfer->abort->load() ? 1 : 0;
}

// A partial download's chunk record: an empty object when there is none, nullopt when it cannot be read now.
std::optional<Json> read_meta(const std::filesystem::path& path) {
    const FileRead file = read_file_state(path, kFilePatience);
    if (file.state == FileState::Unreadable) { return std::nullopt; }
    if (file.state == FileState::Missing) { return Json::object(); }
    try {
        Json meta = Json::parse(file.text);
        return meta.is_object() ? meta : Json::object(); // an array or a number is no record
    } catch (const Json::exception&) { return Json::object(); }
}

// A file's partial download beside its final path, and the partial's chunk record.
struct PartPaths {
    std::filesystem::path part, meta;
};
PartPaths part_paths(const std::filesystem::path& final_path) {
    PartPaths out{final_path, {}};
    out.part += ".part";
    out.meta = out.part;
    out.meta += ".json";
    return out;
}
// Where an update parks the installed file it replaces, until all of them are replaced.
std::filesystem::path backup_of(std::filesystem::path final_path) { return final_path += ".infernix-old"; }
// Removes a file's partial download and its chunk record (a cancelled job's, or one whose checksum failed).
void remove_partial(const std::filesystem::path& final_path) {
    const PartPaths paths = part_paths(final_path);
    std::error_code ignored;
    std::filesystem::remove(paths.part, ignored);
    std::filesystem::remove(paths.meta, ignored);
}

// The chunks of a file's partial download that are on the disk and can be resumed: the partial file exists at the
// file's size and its record (an object) names this size, chunk size and revision. Every chunk is not done (all
// zero) when nothing can be resumed. Enqueueing's free-space estimate and the transfer both use it.
struct ResumeState {
    bool resumable = false;
    std::vector<char> done;
    std::uint64_t bytes = 0; // the finished chunks' bytes
    bool unreadable = false; // a partial file whose record cannot be read: its chunks are not known, nor lost
};
ResumeState resume_state(const PartPaths& paths, std::uint64_t size, const std::string& revision) {
    ResumeState state;
    const std::uint64_t chunks = size == 0 ? 0 : (size + kChunkBytes - 1) / kChunkBytes;
    state.done.assign(chunks, 0);
    std::error_code error;
    if (!std::filesystem::is_regular_file(paths.part, error) ||
        std::filesystem::file_size(paths.part, error) != size || error) {
        return state;
    }
    const std::optional<Json> record = read_meta(paths.meta);
    if (!record) {
        state.unreadable = true;
        return state;
    }
    const Json& meta = *record;
    state.resumable = json_or<std::uint64_t>(meta, "size", 0) == size &&
                      json_or<std::uint64_t>(meta, "chunk", 0) == kChunkBytes &&
                      json_or<std::string>(meta, "revision", "") == revision && meta.contains("done") &&
                      meta["done"].is_array();
    if (!state.resumable) { return state; }
    for (const Json& index : meta["done"]) {
        if (index.is_number_unsigned() && index.get<std::uint64_t>() < chunks) { state.done[index.get<std::uint64_t>()] = 1; }
    }
    for (std::uint64_t i = 0; i < chunks; ++i) {
        if (state.done[i]) { state.bytes += std::min(kChunkBytes, size - i * kChunkBytes); }
    }
    return state;
}

// A path as a comparison key: the same file however it is spelled (separators, `.` and `..`, links, and case on
// Windows, where the filesystem ignores it).
std::string path_key(const std::filesystem::path& path) { return path_identity(path); }

// A job that still has work to do (it can run or be resumed).
bool unfinished(const DownloadJob& job) {
    return job.state == "queued" || job.state == "running" || job.state == "verifying" || job.state == "paused" ||
           job.state == "failed";
}

} // namespace

std::string path_identity(const std::filesystem::path& path) {
    std::error_code error;
    // weakly_canonical resolves links and `.`/`..` through the folders that exist; the rest is normalised lexically.
    std::filesystem::path resolved = std::filesystem::weakly_canonical(path, error);
    if (error) { resolved = path.lexically_normal(); }
#ifdef _WIN32
    return lower(path_utf8(resolved)); // NTFS compares names without regard to case
#else
    return path_utf8(resolved);
#endif
}

Downloads::Downloads(Hooks hooks) : hooks_(std::move(hooks)) {
    load();
    worker_ = std::thread([this] { run(); });
    // A reporter that fails to start leaves this constructor by its exception: the worker is stopped and
    // joined first (a joinable std::thread destroyed would end the launcher; the class of CU-07 / RX-18).
    try {
        reporter_ = std::thread([this] {
            std::uint64_t previous = 0;
            std::string previous_id;
            auto last = std::chrono::steady_clock::now();
            int ticks = 0;
            std::unique_lock lock(mutex_);
            while (!stopping_) {
                cv_.wait_for(lock, std::chrono::seconds(1));
                if (stopping_) { break; }
                DownloadJob* job = running_id_.empty() ? nullptr : find_locked(running_id_);
                if (job == nullptr) {
                    previous_id.clear();
                    continue;
                }
                std::uint64_t done = 0;
                for (const auto& file : job->files) { done += file->done.load(); }
                const auto now       = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double>(now - last).count();
                last                 = now;
                if (previous_id == job->id && elapsed > 0.0 && done >= previous) {
                    const double instant = static_cast<double>(done - previous) / elapsed;
                    job->speed_bps       = job->speed_bps == 0.0 ? instant : 0.7 * job->speed_bps + 0.3 * instant;
                }
                previous    = done;
                previous_id = job->id;
                if (++ticks % 10 == 0) { save_locked(); }
                lock.unlock();
                notify();
                lock.lock();
            }
        });
    } catch (...) {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        interrupt_ = true;
        cv_.notify_all();
        worker_.join();
        throw;
    }
}

Downloads::~Downloads() { shutdown(); }

void Downloads::shutdown() {
    {
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        stopping_ = true;
    }
    interrupt_ = true;
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
    if (reporter_.joinable()) { reporter_.join(); }
    std::lock_guard lock(mutex_);
    save_locked();
}

void Downloads::restore() {
    {
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        load();
    }
    cv_.notify_all();
    notify();
}

void Downloads::notify() {
    if (hooks_.changed) { hooks_.changed(list()); }
}

DownloadJob* Downloads::find_locked(const std::string& id) {
    for (const auto& job : jobs_) {
        if (job->id == id) { return job.get(); }
    }
    return nullptr;
}

Json Downloads::job_json_locked(const DownloadJob& job) const {
    Json files       = Json::array();
    std::uint64_t total = 0, done = 0;
    for (const auto& file : job.files) {
        const std::uint64_t file_done = std::min(file->done.load(), file->bytes);
        total += file->bytes;
        done += file_done;
        files.push_back({{"path", file->path},
                         {"bytes", file->bytes},
                         {"sha256", file->sha256 ? Json(*file->sha256) : Json(nullptr)},
                         {"git_blob", file->git_blob ? Json(*file->git_blob) : Json(nullptr)},
                         {"done", file_done},
                         {"state", file->state},
                         {"error", file->error ? Json(*file->error) : Json(nullptr)}});
    }
    const bool running = job.state == "running";
    Json eta           = nullptr;
    if (running && job.speed_bps > 1.0 && total > done) {
        eta = static_cast<double>(total - done) / job.speed_bps;
    }
    return {{"id", job.id},
            {"repo", job.repo},
            {"revision", job.revision},
            {"target_dir", path_utf8(job.target_dir)},
            {"files", files},
            {"total", total},
            {"done", done},
            {"speed_bps", running ? job.speed_bps : 0.0},
            {"eta_s", eta},
            {"state", job.state},
            {"error", job.error ? Json(*job.error) : Json(nullptr)},
            {"created_at", job.created_at},
            {"finished_at", job.finished_at ? Json(*job.finished_at) : Json(nullptr)},
            {"finish_seq", job.finish_seq}};
}

Json Downloads::list() const {
    std::lock_guard lock(mutex_);
    Json out = Json::array();
    for (const auto& job : jobs_) { out.push_back(job_json_locked(*job)); }
    return out;
}

Json Downloads::provenance() const {
    std::lock_guard lock(mutex_);
    Json out = Json::array();
    for (const auto& job : retired_) { out.push_back(job_json_locked(*job)); }
    for (const auto& job : jobs_) { out.push_back(job_json_locked(*job)); }
    return out;
}

bool Downloads::active() const {
    std::lock_guard lock(mutex_);
    return std::any_of(jobs_.begin(), jobs_.end(), [](const auto& job) {
        return job->state == "running" || job->state == "queued" || job->state == "verifying";
    });
}

Json Downloads::create(const Json& request) { return plan(request, false); }

Json Downloads::estimate(const Json& request) { return plan(request, true); }

// A file's installed record: the newest finished download of it into this folder, listed or not.
std::optional<Json> Downloads::installed_record(const std::string& repo, const std::filesystem::path& target_dir,
                                                const std::string& path) const {
    std::lock_guard lock(mutex_);
    const std::string key = path_identity(target_dir);
    const DownloadJob* newest = nullptr;
    const DownloadFile* found = nullptr;
    const auto visit          = [&](const DownloadJob& job) {
        if (job.state != "done" || job.repo != repo || path_identity(job.target_dir) != key) { return; }
        for (const auto& file : job.files) {
            if (file->path != path || (file->state != "done" && file->state != "skipped")) { continue; }
            if (newest == nullptr || job.finish_seq >= newest->finish_seq) {
                newest = &job;
                found  = file.get();
            }
        }
    };
    for (const auto& job : retired_) { visit(*job); }
    for (const auto& job : jobs_) { visit(*job); }
    if (found == nullptr) { return std::nullopt; }
    return Json{{"bytes", found->bytes},
                {"sha256", found->sha256 ? Json(*found->sha256) : Json(nullptr)},
                {"git_blob", found->git_blob ? Json(*found->git_blob) : Json(nullptr)}};
}

Json Downloads::plan(const Json& request, bool estimate_only) {
    const std::string repo = json_or<std::string>(request, "repo", "");
    if (!valid_repo_id(repo)) { throw std::invalid_argument("not a Hugging Face repository id: " + repo); }
    const std::string dest = trim(json_or<std::string>(request, "dest_dir", ""));
    if (dest.empty()) { throw std::invalid_argument("choose a destination folder"); }
    const std::filesystem::path dest_dir = utf8_path(dest);
    if (!dest_dir.is_absolute()) { throw std::invalid_argument("the destination must be an absolute path"); }
    if (!request.contains("files") || !request["files"].is_array() || request["files"].empty()) {
        throw std::invalid_argument("select at least one file");
    }
    // `main`, or the commit an update was previewed at (its files are then exactly the previewed ones).
    const std::string revision = json_or<std::string>(request, "revision", "main");
    const HfListing listing    = hooks_.list_files ? hooks_.list_files(repo, revision)
                                                   : hf_list_files(repo, hooks_.token ? hooks_.token() : std::string{},
                                                                   nullptr, revision);
    auto job        = std::make_unique<DownloadJob>();
    job->id         = new_id();
    job->repo       = repo;
    job->revision   = listing.revision;
    job->dest_dir   = dest_dir;
    job->replace    = json_or<bool>(request, "replace", false);
    // A LoRA adapter's files have the same names in every adapter repository: one always gets a folder of its own (a
    // second would otherwise land on the first's files, or skip them as already there). An update goes into the
    // folder it updates, exactly: that already is the adapter's own.
    const bool adapter = std::any_of(request["files"].begin(), request["files"].end(), [](const Json& entry) {
        return entry.is_string() &&
               (entry.get<std::string>() == "adapter_config.json" || entry.get<std::string>() == "adapter_model.safetensors");
    });
    job->target_dir = job->replace ? dest_dir
                      : adapter    ? dest_dir / utf8_path(adapter_folder_name(repo))
                      : json_or<bool>(request, "subfolder", true) ? dest_dir / utf8_path(repo.substr(repo.find('/') + 1))
                                                                  : dest_dir;
    job->created_at = now_ms();
    std::uint64_t needed = 0, total = 0, unverified = 0;
    std::vector<std::string> up_to_date;
    std::set<std::string> destinations; // a destination twice would share its .part and backup (a commit would lose the original)
    for (const Json& entry : request["files"]) {
        if (!entry.is_string()) { throw std::invalid_argument("file names must be strings"); }
        const std::string path = entry.get<std::string>();
        if (!safe_relative(path)) { throw std::invalid_argument("unsafe file path: " + path); }
        if (!destinations.insert(path_identity(job->target_dir / utf8_path(path))).second) {
            throw std::invalid_argument(path + " is listed twice (or twice under another spelling)");
        }
        const auto it = std::find_if(listing.files.begin(), listing.files.end(),
                                     [&](const HfFile& file) { return file.path == path; });
        if (it == listing.files.end()) { throw std::invalid_argument(path + " is not in " + repo); }
        // A size the Hub did not give would download as an empty file and install it.
        if (!it->size_known) { throw std::invalid_argument("huggingface.co gave no size for " + path + ": it cannot be downloaded safely"); }
        auto file    = std::make_unique<DownloadFile>();
        file->path   = path;
        file->bytes    = it->size;
        file->sha256   = it->sha256;
        file->git_blob = it->git_blob;
        // What still has to arrive: not a file already there whole (unless replacing it), less what
        // an interrupted download left.
        const std::filesystem::path final_path = job->target_dir / utf8_path(path);
        std::error_code error;
        const bool present = std::filesystem::file_size(final_path, error) == it->size && !error;
        // A download that is not a replacement never overwrites a file of another size already there (RX-713): only
        // a Replace job's transaction may change installed files.
        std::error_code exists_error;
        if (!job->replace && !present && std::filesystem::exists(final_path, exists_error)) {
            throw std::invalid_argument(path_utf8(final_path) + " already exists with other content: download into "
                                        "another folder, or update the model to replace it");
        }
        if (job->replace && present) {
            // An update of a file that is already what the revision lists (a previewed update that has since been
            // installed): not fetched again.
            const std::optional<Json> known = installed_record(repo, job->target_dir, path);
            bool same =
                known && json_or<std::uint64_t>(*known, "bytes", 0) == it->size &&
                ((it->sha256 && known->value("sha256", Json(nullptr)) == Json(*it->sha256)) ||
                 (!it->sha256 && it->git_blob && known->value("git_blob", Json(nullptr)) == Json(*it->git_blob)));
            // The record says what was installed then: the bytes there now (damage of the same length, a file
            // restored by hand) are checked before they stand in for the update. A preview does not hash; it
            // lists the file as unverified, as a plain download's same-size files are.
            if (same && (it->sha256 || it->git_blob) && (!hooks_.verify || hooks_.verify())) {
                if (estimate_only) {
                    unverified += it->size;
                } else {
                    const std::atomic<bool> never{false};
                    const std::optional<std::string> digest =
                        it->sha256 ? sha256_file(final_path, nullptr, never) : git_blob_id_file(final_path, never);
                    same = digest && *digest == (it->sha256 ? *it->sha256 : *it->git_blob);
                }
            }
            if (same) {
                up_to_date.push_back(path);
                continue;
            }
        }
        if (job->replace || !present) {
            // A resumable partial file has its finished chunks on disk already (as the transfer will find them).
            needed += it->size - resume_state(part_paths(final_path), it->size, listing.revision).bytes;
        }
        // A same-size file already there is hashed when the job runs (the Hub gave a checksum and verify is on) and
        // fetched again if it differs: its size is reported apart, as bytes that may still be needed.
        if (!job->replace && present && (it->sha256 || it->git_blob) && (!hooks_.verify || hooks_.verify())) {
            unverified += it->size;
        }
        total += it->size;
        job->files.push_back(std::move(file));
    }
    if (job->replace && job->files.empty() && !estimate_only) {
        throw std::invalid_argument("already installed: every file of this update is what " + repo + " lists at " +
                                    listing.revision + " (check for updates again)");
    }
    // Room on the destination's drive (its nearest existing folder), with 1 GiB to spare.
    std::filesystem::path probe = dest_dir;
    std::error_code space_error;
    while (!probe.empty() && !std::filesystem::exists(probe, space_error) && probe.has_parent_path() &&
           probe.parent_path() != probe) {
        probe = probe.parent_path();
    }
    const std::filesystem::space_info space = std::filesystem::space(probe, space_error);
    if (estimate_only) {
        // What the dialog gates on: the bytes this destination and revision still need (validated partial chunks and
        // files already there are not counted), the room, and what was left out as installed.
        return {{"revision", listing.revision},
                {"target_dir", path_utf8(job->target_dir)},
                {"total_bytes", total},
                {"needed_bytes", needed},
                {"unverified_bytes", unverified},
                {"free_bytes", space_error ? Json(nullptr) : Json(space.available)},
                {"spare_bytes", 1ull << 30},
                {"up_to_date", up_to_date}};
    }
    if (!space_error && space.available < needed + (1ull << 30)) {
        throw std::invalid_argument("not enough free space on " + path_utf8(probe.root_path()) + ": the download needs " +
                                    format_bytes(needed) + " (and 1 GiB to spare), " + format_bytes(space.available) +
                                    " is free");
    }
    Json created;
    {
        std::lock_guard lock(mutex_);
        // A file's `.part` and chunk record are named from its final path, so one job at a time may hold a path.
        for (const auto& file : job->files) {
            const std::filesystem::path final_path = job->target_dir / utf8_path(file->path);
            if (held_by_other_locked(final_path, *job)) {
                throw std::invalid_argument(file->path + " in " + path_utf8(job->target_dir) +
                                            " is already part of another unfinished download: resume or cancel that one");
            }
        }
        created = job_json_locked(*job);
        jobs_.push_back(std::move(job));
        save_locked();
    }
    cv_.notify_all();
    notify();
    return created;
}

bool Downloads::held_by_other_locked(const std::filesystem::path& final_path, const DownloadJob& self) const {
    const std::string key = path_key(final_path);
    for (const auto& other : jobs_) {
        if (other.get() == &self || !unfinished(*other)) { continue; }
        for (const auto& file : other->files) {
            if (file->state == "done" || file->state == "skipped") { continue; }
            if (path_key(other->target_dir / utf8_path(file->path)) == key) { return true; }
        }
    }
    return false;
}

void Downloads::pause(const std::string& id) {
    {
        std::lock_guard lock(mutex_);
        DownloadJob* job = find_locked(id);
        // Not while its files are being installed (see cancel()).
        if (job == nullptr || job->committing ||
            (job->state != "queued" && job->state != "running" && job->state != "verifying")) {
            return;
        }
        job->state = "paused";
        if (running_id_ == id) { interrupt_ = true; }
        save_locked();
    }
    cv_.notify_all();
    notify();
}

void Downloads::resume(const std::string& id) {
    {
        std::lock_guard lock(mutex_);
        DownloadJob* job = find_locked(id);
        if (job == nullptr || (job->state != "paused" && job->state != "failed")) { return; }
        job->state = "queued";
        job->error.reset();
        for (const auto& file : job->files) {
            if (file->state == "failed" || file->state == "paused") {
                file->state = "queued";
                file->error.reset();
            }
        }
        save_locked();
    }
    cv_.notify_all();
    notify();
}

void Downloads::cancel(const std::string& id) {
    {
        std::lock_guard lock(mutex_);
        DownloadJob* job = find_locked(id);
        // A job whose files are being installed is past the point of no return: it finishes (the installed files
        // change all together), and says so by its state, not "cancelled".
        if (job == nullptr || job->state == "done" || job->state == "cancelled" || job->committing) { return; }
        const bool running = running_id_ == id;
        job->state         = "cancelled";
        job->finished_at   = now_ms();
        if (running) {
            interrupt_ = true; // the worker removes the partial files
        } else {
            // Removed under the lock: a job enqueued for the same path after this one released it cannot start writing
            // before its predecessor's leftovers are gone (and then would lose its own data to them).
            for (const auto& file : job->files) {
                if (file->state == "done" || file->state == "skipped") { continue; }
                const std::filesystem::path final_path = job->target_dir / utf8_path(file->path);
                // Another unfinished job's partial data under the same name is its own, not this job's to remove.
                if (!held_by_other_locked(final_path, *job)) { remove_partial(final_path); }
            }
        }
        save_locked();
    }
    cv_.notify_all();
    notify();
}

bool Downloads::remove(const std::string& id) {
    {
        std::unique_lock lock(mutex_);
        // A cancelled job stays the worker's until it has stopped and removed its partial files: wait for that (the
        // transfer ends within moments of the cancel).
        if (const DownloadJob* waiting = find_locked(id); waiting != nullptr && waiting->state == "cancelled") {
            cv_.wait_for(lock, std::chrono::seconds(10), [&] { return running_id_ != id; });
        }
        DownloadJob* job = find_locked(id);
        if (job == nullptr) { return true; }
        if (running_id_ == id || job->state == "running" || job->state == "verifying" || job->state == "queued" ||
            job->state == "paused") {
            return false;
        }
        // A finished download leaves the list but not the record of what it installed: the update check reads that.
        for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
            if ((*it)->id == id && (*it)->state == "done") {
                retired_.push_back(std::move(*it));
                break;
            }
        }
        jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [&](const auto& j) { return !j || j->id == id; }), jobs_.end());
        save_locked();
    }
    notify();
    return true;
}

void Downloads::run() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        DownloadJob* next = nullptr;
        for (const auto& job : jobs_) {
            if (job->state == "queued") {
                next = job.get();
                break;
            }
        }
        if (next == nullptr) {
            cv_.wait(lock);
            continue;
        }
        running_id_     = next->id;
        next->state     = "running";
        next->error.reset();
        next->speed_bps = 0.0;
        interrupt_      = false;
        lock.unlock();
        notify();
        {
            const serve::KeepAwake::Hold awake = hooks_.keep_awake && hooks_.keep_awake() ? keep_awake_.hold() : serve::KeepAwake::Hold{};
            run_job(*next);
        }
        lock.lock();
        if (next->state == "cancelled") {
            for (const auto& file : next->files) {
                if (file->state == "done" || file->state == "skipped") { continue; }
                const std::filesystem::path final_path = next->target_dir / utf8_path(file->path);
                if (!held_by_other_locked(final_path, *next)) { remove_partial(final_path); }
            }
        }
        running_id_.clear(); // the job is the caller's again (remove() waits for this)
        cv_.notify_all();
        save_locked();
        lock.unlock();
        notify();
        lock.lock();
    }
}

void Downloads::run_job(DownloadJob& job) {
    // A failure changes the job only while it runs: a cancel or pause set meanwhile stays (as the done transition
    // below), so a cancelled job keeps its state and has its partial files removed (run()).
    const auto fail = [&](DownloadFile* file, const std::string& message) {
        bool failed = false;
        {
            std::lock_guard lock(mutex_);
            if (file != nullptr) {
                file->state = "failed";
                file->error = message;
            }
            if (job.state == "running" || job.state == "verifying") {
                job.state = "failed";
                job.error = message;
                failed    = true;
            }
        }
        if (failed && hooks_.failed) { hooks_.failed(job.repo, message); }
    };
    // Whether a file has a checksum to be held to: the Hub gave one and verification is on.
    const auto verifies = [&](const DownloadFile& file) {
        return (file.sha256 || file.git_blob) && (!hooks_.verify || hooks_.verify());
    };
    // A file's bytes against the Hub's checksum (the job says `verifying` meanwhile). A finished file keeps its `done`
    // or `skipped`: a launcher that dies during the check saves it as what it was, and the next run checks it again.
    enum class Check { Match, Mismatch, Unreadable, Interrupted };
    const auto check_digest = [&](DownloadFile& file, const std::filesystem::path& path) {
        bool finished_file = false;
        {
            std::lock_guard lock(mutex_);
            finished_file = file.state == "done" || file.state == "skipped";
            if (!finished_file) { file.state = "verifying"; }
            // Only from running: a pause or cancel set since the last interrupt check stays (it stops this job).
            if (job.state == "running") { job.state = "verifying"; }
        }
        notify();
        const std::optional<std::string> digest =
            file.sha256 ? sha256_file(path, nullptr, interrupt_) : git_blob_id_file(path, interrupt_);
        const std::string& expected = file.sha256 ? *file.sha256 : *file.git_blob;
        if (interrupt_) {
            std::lock_guard lock(mutex_);
            if (!finished_file) { file.state = "paused"; }
            return Check::Interrupted;
        }
        {
            std::lock_guard lock(mutex_);
            if (job.state == "verifying") { job.state = "running"; }
        }
        if (!digest) { return Check::Unreadable; }
        return *digest == expected ? Check::Match : Check::Mismatch;
    };
    std::error_code error;
    std::filesystem::create_directories(job.target_dir, error);
    if (error) {
        fail(nullptr, "cannot create " + path_utf8(job.target_dir) + ": " + error_text(error));
        return;
    }
    // Set when a pause, a cancel or the launcher stopping leaves files unvisited: the job is then not done, even where
    // its state still says running (the launcher stopping does not change it).
    bool stopped = false;
    for (const auto& file_ptr : job.files) {
        DownloadFile& file = *file_ptr;
        bool resumed_staged = false;
        bool installed_before = false; // an update that stopped in its commit had put this file in its place already
        bool finished_before = false; // done or skipped in an earlier run of this job, and still there
        {
            std::lock_guard lock(mutex_); // resume() rewrites a paused or failed file's state
            if (file.state == "done" || file.state == "skipped") {
                // Done while the job ran earlier: the file is only still done when it is still there (it may have been
                // deleted while another file of the job was paused).
                std::error_code present_error;
                const std::filesystem::path installed = job.target_dir / utf8_path(file.path);
                if (std::filesystem::is_regular_file(installed, present_error) &&
                    std::filesystem::file_size(installed, present_error) == file.bytes && !present_error) {
                    finished_before = true;
                } else {
                    file.state = "queued";
                    file.done  = 0;
                }
            }
            if (file.state == "staged") {
                // Staged by an earlier run of this update (it was paused or failed, or the launcher restarted): kept
                // while its downloaded file is there at the size it was staged at. The file sat on disk while the job
                // was stopped, so it is checked again below like a file just downloaded before it can be installed.
                const std::filesystem::path place  = job.target_dir / utf8_path(file.path);
                const std::filesystem::path staged = part_paths(place).part;
                const auto whole = [&](const std::filesystem::path& at) {
                    std::error_code staged_error;
                    return std::filesystem::is_regular_file(at, staged_error) && std::filesystem::file_size(at, staged_error) == file.bytes &&
                           !staged_error;
                };
                std::error_code backup_error;
                if (whole(staged)) {
                    resumed_staged = true;
                } else if (job.replace && std::filesystem::exists(backup_of(place), backup_error) && whole(place)) {
                    // The backup beside it is the original: fetched again, its commit would take that for a stale one.
                    resumed_staged   = true;
                    installed_before = true;
                } else {
                    file.state = "queued";
                    file.done  = 0;
                }
            }
        }
        if (interrupt_) {
            stopped = true;
            break;
        }
        const std::filesystem::path final_path = job.target_dir / utf8_path(file.path);
        if (finished_before) {
            // It sat on disk while the job was stopped, where its bytes can change without its size: held to the
            // checksum again, under the verification setting of now, before this job may end done.
            if (!verifies(file)) { continue; }
            const Check check = check_digest(file, final_path);
            if (check == Check::Interrupted) {
                stopped = true;
                break;
            }
            if (check == Check::Match) { continue; }
            // A file that cannot be read (another program holds it, a drive dropped out) is not a wrong one: it keeps
            // what it was, and a resume checks it again.
            if (check == Check::Unreadable) {
                fail(nullptr, "cannot read " + path_utf8(final_path) + " to check it again: resume to try again");
                return;
            }
            // An update replaces what is installed, so it fetches the file again below. A plain download does not.
            if (!job.replace) {
                {
                    std::lock_guard lock(mutex_);
                    file.done = 0;
                }
                fail(&file, path_utf8(final_path) + " changed after this download finished it (checksum mismatch) and is "
                            "left as it is: move it away and resume to download it again");
                return;
            }
            std::lock_guard lock(mutex_);
            file.state = "queued";
            file.done  = 0;
        }
        std::filesystem::create_directories(final_path.parent_path(), error);
        std::error_code size_error;
        if (!job.replace && std::filesystem::is_regular_file(final_path, size_error) &&
            std::filesystem::file_size(final_path, size_error) == file.bytes) {
            // The size alone does not make it the revision's file (another revision's weights can be as large): it is
            // checked like a download when the Hub gave a checksum, else taken as it is.
            bool same = true;
            if (verifies(file)) {
                const Check check = check_digest(file, final_path);
                if (check == Check::Interrupted) {
                    stopped = true;
                    break;
                }
                if (check == Check::Unreadable) {
                    fail(&file, "cannot read " + path_utf8(final_path) + " to check it: resume to try again");
                    return;
                }
                same = check == Check::Match;
            }
            if (same) {
                std::lock_guard lock(mutex_);
                file.done  = file.bytes;
                file.state = "skipped";
                continue;
            }
        }
        // A file of this name that is not this revision's (another size, or the same size and another checksum) is not
        // replaced (RX-713): only a Replace job's transaction may change installed files.
        std::error_code present_error;
        if (!job.replace && !resumed_staged && std::filesystem::exists(final_path, present_error)) {
            fail(&file, "a different file of this name is already there: download into another folder, or update the "
                        "model to replace it");
            return;
        }
        bool complete = true;
        if (!resumed_staged) {
            {
                std::lock_guard lock(mutex_);
                file.state = "downloading";
                file.error.reset();
            }
            notify();
            complete = download_file(job, file, final_path);
            if (interrupt_) {
                std::lock_guard lock(mutex_);
                file.state = "paused";
                stopped    = true;
                break;
            }
        }
        if (!complete) {
            fail(&file, file.error.value_or("download failed"));
            return;
        }
        const PartPaths partial           = part_paths(final_path);
        const std::filesystem::path& part = installed_before ? final_path : partial.part;
        if (verifies(file)) {
            const Check check = check_digest(file, part);
            if (check == Check::Interrupted) {
                stopped = true;
                break;
            }
            if (check == Check::Unreadable) {
                const std::string message = "cannot read the downloaded file to check it: it is kept, resume to try again";
                if (resumed_staged) { // it stays staged: a resume checks it where it is, and fetches nothing
                    {
                        std::lock_guard lock(mutex_);
                        file.state = "staged";
                    }
                    fail(nullptr, message);
                } else {
                    fail(&file, message);
                }
                return;
            }
            if (check == Check::Mismatch) {
                // An installed one is moved out of the way of its backup, the original, which the commit then puts back first.
                std::error_code removed;
                if (installed_before) { std::filesystem::remove(final_path, removed); }
                remove_partial(final_path);
                file.done = 0;
                fail(&file, "checksum mismatch: the file was deleted; resume to download it again");
                return;
            }
        }
        if (job.replace) {
            // An update changes nothing installed until every file is here and checked (commit_staged below): a file
            // that fails, a pause or a cancel meanwhile leaves the installed files as they were.
            {
                std::lock_guard lock(mutex_);
                file.state = "staged";
                file.done  = file.bytes;
            }
            notify();
            continue;
        }
        // A file that appeared at the destination meanwhile is not overwritten either (RX-713).
        std::error_code appeared_error;
        if (std::filesystem::exists(final_path, appeared_error)) {
            fail(&file, path_utf8(final_path) + " appeared during the download and is not replaced; the download is "
                        "kept at " + path_utf8(part));
            return;
        }
        std::filesystem::rename(part, final_path, error);
        if (error) {
            fail(&file, "cannot rename " + path_utf8(part) + ": " + error_text(error));
            return;
        }
        std::filesystem::remove(partial.meta, error);
        {
            std::lock_guard lock(mutex_);
            file.state = "done";
            file.done  = file.bytes;
        }
        notify();
    }
    if (job.replace) {
        bool staged = false;
        {
            std::lock_guard lock(mutex_);
            staged = !stopped && job.state == "running" &&
                     std::all_of(job.files.begin(), job.files.end(), [](const auto& file) {
                         return file->state == "staged" || file->state == "done" || file->state == "skipped";
                     });
            // The decision and the mark are one step: a cancel or pause before it stops the job, one after it is too late.
            if (staged) { job.committing = true; }
        }
        if (staged && hooks_.in_use) {
            // A model that began using these files while the transfer ran: the staged files wait (resume installs them).
            const std::string busy = hooks_.in_use(job.target_dir);
            if (!busy.empty()) {
                {
                    std::lock_guard lock(mutex_);
                    job.committing = false;
                }
                fail(nullptr, busy + "; the downloaded files are kept: Resume installs them once it is unloaded");
                return;
            }
        }
        if (staged) {
            const std::string problem = commit_staged(job);
            if (!problem.empty()) {
                {
                    std::lock_guard lock(mutex_);
                    job.committing = false; // nothing was installed: a pause or cancel applies again
                }
                fail(nullptr, problem);
                return;
            }
            // The mark stays until the job is done (below): a cancel between the two would otherwise call installed
            // files cancelled.
        }
    }
    bool finished = false;
    {
        std::lock_guard lock(mutex_);
        job.committing = false;
        if (job.state == "running" && !stopped) {
            job.state       = "done";
            job.finished_at = now_ms();
            job.finish_seq  = ++finish_counter_;
            finished        = true;
        }
    }
    if (finished && hooks_.finished) { hooks_.finished(job.dest_dir, job.target_dir, job.repo); }
}

std::string Downloads::commit_staged(DownloadJob& job) {
    struct Step {
        DownloadFile* file = nullptr;
        std::filesystem::path final_path, part, backup;
        bool moved_old  = false;
        bool installed  = false;
    };
    std::vector<Step> steps;
    {
        std::lock_guard lock(mutex_);
        for (const auto& file : job.files) {
            if (file->state != "staged") { continue; }
            Step step;
            step.file       = file.get();
            step.final_path = job.target_dir / utf8_path(file->path);
            step.part       = part_paths(step.final_path).part;
            step.backup     = backup_of(step.final_path);
            steps.push_back(std::move(step));
        }
    }
    std::error_code error;
    std::string problem;
    std::string rollback_errors;
    // Two steps on one destination would share its part and backup (the second parks the first's original and loses it).
    {
        std::set<std::string> destinations;
        for (const Step& step : steps) {
            if (!destinations.insert(path_identity(step.final_path)).second) {
                return "the update names " + path_utf8(step.final_path) + " twice (the installed files were left as they were)";
            }
        }
    }
    for (Step& step : steps) {
        // A backup left by an earlier attempt that stopped (the launcher exited, or an install failed) between moving the
        // installed file aside and putting the new one in its place may hold the only copy of the original: it is put
        // back, or kept as this update's own backup, never deleted first.
        if (std::filesystem::exists(step.backup, error)) {
            const bool live = std::filesystem::exists(step.final_path, error);
            const bool part = std::filesystem::exists(step.part, error);
            if (!live) {
                std::filesystem::rename(step.backup, step.final_path, error);
                if (error) {
                    problem = "cannot resume the update";
                    rollback_errors = "cannot restore " + path_utf8(step.final_path) + " from " + path_utf8(step.backup) +
                                      ": " + error_text(error);
                    break;
                }
            } else if (!part) {
                // The new file is already in place (that attempt stopped after installing it): the backup is still the
                // original this update replaces, kept for a rollback.
                step.moved_old = true;
                step.installed = true;
                continue;
            } else {
                std::filesystem::remove(step.backup, error); // both files are there: the backup is stale
            }
        }
        error.clear();
        if (std::filesystem::exists(step.final_path, error)) {
            std::filesystem::rename(step.final_path, step.backup, error);
            if (error) {
                problem = "cannot replace " + path_utf8(step.final_path) + ": " + error_text(error);
                break;
            }
            step.moved_old = true;
        }
        std::filesystem::rename(step.part, step.final_path, error);
        if (error) {
            problem = "cannot install " + path_utf8(step.final_path) + ": " + error_text(error);
            break;
        }
        step.installed = true;
    }
    if (!problem.empty()) {
        // Keep the original backup if moving the new file back fails. A
        // later retry can resume that step as an interrupted installation.
        const auto put_back = [&](const auto& from, const auto& to) {
            std::error_code failure;
            std::filesystem::rename(from, to, failure);
            if (!failure) { return true; }
            if (!rollback_errors.empty()) { rollback_errors += "; "; }
            rollback_errors += "cannot move " + path_utf8(from) + " to " + path_utf8(to) + ": " + error_text(failure);
            return false;
        };
        for (auto step = steps.rbegin(); step != steps.rend(); ++step) {
            if (step->installed && !put_back(step->final_path, step->part)) { continue; }
            if (step->moved_old) { put_back(step->backup, step->final_path); }
        }
        if (!rollback_errors.empty()) { return problem + " (rollback incomplete: " + rollback_errors + ")"; }
        return problem + " (the files already installed were left as they were)";
    }
    for (const Step& step : steps) {
        std::filesystem::remove(step.backup, error);
        std::filesystem::remove(part_paths(step.final_path).meta, error);
        std::lock_guard lock(mutex_);
        step.file->state = "done";
        step.file->done  = step.file->bytes;
    }
    notify();
    return {};
}

bool Downloads::download_file(DownloadJob& job, DownloadFile& file, const std::filesystem::path& final_path) {
    const PartPaths partial               = part_paths(final_path);
    const std::filesystem::path& part      = partial.part;
    const std::filesystem::path& meta_path = partial.meta;
    const std::uint64_t size   = file.bytes;
    const std::uint64_t chunks = size == 0 ? 0 : (size + kChunkBytes - 1) / kChunkBytes;

    // Resume from the recorded chunks when the partial file belongs to the same revision.
    ResumeState resume = resume_state(partial, size, job.revision);
    if (resume.unreadable) { // fetched anew, the chunks on the disk would be thrown away
        std::lock_guard lock(mutex_);
        file.error = "cannot read " + path_utf8(meta_path) + ": resume the download to try again";
        return false;
    }
    std::vector<char>& done = resume.done;
    std::error_code error;
    const bool resumable = resume.resumable;
    if (!resumable) { std::filesystem::remove(part, error); }
    PartFile out(part);
    if (!out.ok() || (!resumable && !out.resize(size))) {
        std::lock_guard lock(mutex_); // list() reads it under the lock
        file.error = "cannot write " + path_utf8(part);
        return false;
    }
    file.done = resume.bytes;

    std::mutex meta_mutex;
    std::mutex save_mutex; // one record write at a time
    auto last_meta_save = std::chrono::steady_clock::now();
    const auto save_meta = [&](bool force) {
        // One record at a time, from snapshot to publication: a snapshot taken earlier must not be written after a later
        // one (an interruption before the next save would then forget finished chunks). A periodic save that finds
        // another in progress leaves it to that one.
        std::unique_lock save(save_mutex, std::defer_lock);
        if (force) {
            save.lock();
        } else if (!save.try_lock()) {
            return;
        }
        Json indices = Json::array();
        {
            std::lock_guard lock(meta_mutex);
            const auto now = std::chrono::steady_clock::now();
            if (!force && now - last_meta_save < std::chrono::seconds(3)) { return; }
            last_meta_save = now;
            for (std::uint64_t i = 0; i < chunks; ++i) {
                if (done[i]) { indices.push_back(i); }
            }
        }
        // The record names only chunks already on the disk: after a power cut it must not call
        // the zeros of a preallocated file done.
        if (!out.flush()) { return; }
        try {
            write_file_atomic(meta_path, Json{{"size", size}, {"chunk", kChunkBytes}, {"revision", job.revision},
                                              {"done", indices}}
                                             .dump());
        } catch (const std::exception&) {}
    };

    const std::string url   = hf_resolve_url(job.repo, job.revision, file.path);
    const std::string token = hooks_.token ? hooks_.token() : std::string{};
    std::atomic<std::uint64_t> next{0};
    std::atomic<bool> abort{false};
    std::mutex error_mutex;
    std::string failure;
    // The first failure ends the file: its message is recorded before `abort` is set, so the other
    // workers' transfers, cut short by it, cannot report their own "aborted" error instead.
    const auto fail = [&](const std::string& message) {
        std::lock_guard lock(error_mutex);
        if (abort) { return; }
        failure = message;
        abort   = true;
    };

    const auto worker = [&] {
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), &curl_easy_cleanup);
        if (!curl) {
            fail("cannot start a transfer (curl_easy_init failed)");
            return;
        }
        curl_slist* headers = nullptr;
        if (!token.empty()) { headers = curl_slist_append(headers, ("Authorization: Bearer " + token).c_str()); }
        for (;;) {
            const std::uint64_t index = next++;
            if (index >= chunks || abort || interrupt_) { break; }
            {
                std::lock_guard lock(meta_mutex);
                if (done[index]) { continue; }
            }
            const std::uint64_t begin = index * kChunkBytes;
            const std::uint64_t bytes = std::min(kChunkBytes, size - begin);
            bool ok                   = false;
            std::string last_error;
            DownloadRetries retries;
            while (!abort && !interrupt_) {
                ChunkTransfer transfer;
                transfer.file       = &out;
                transfer.progress   = &file;
                transfer.offset     = begin;
                transfer.expected   = bytes;
                transfer.whole_file = begin == 0 && bytes == size;
                transfer.interrupt  = &interrupt_;
                transfer.abort      = &abort;
                transfer.curl       = curl.get();
                const std::string range = std::to_string(begin) + "-" + std::to_string(begin + bytes - 1);
                curl_easy_reset(curl.get());
                curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
                curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers);
                curl_easy_setopt(curl.get(), CURLOPT_RANGE, range.c_str());
                curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
                curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 10L);
                curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
                curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
                curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 30L);
                curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, 16384L);
                curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, 60L);
                curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
                curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "infernix-launcher");
#ifdef _WIN32
                curl_easy_setopt(curl.get(), CURLOPT_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_NATIVE_CA));
#endif
                curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_chunk);
                curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &transfer);
                curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
                curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, transfer_progress);
                curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &transfer);
                const CURLcode code = curl_easy_perform(curl.get());
                long status         = 0;
                curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
                if (code == CURLE_OK && transfer.written == bytes && !transfer.bad_status) {
                    ok = true;
                    break;
                }
                // Discard the partial chunk; it is fetched again whole.
                file.done -= transfer.written;
                if (status == 401 || status == 403) {
                    fail("huggingface.co refused " + file.path + " (HTTP " + std::to_string(status) + "): " + kHfAccessHint +
                         ", then resume the download");
                    break;
                }
                if (status == 404) {
                    fail("huggingface.co has no " + file.path + " in " + job.repo + " (HTTP 404)");
                    break;
                }
                if (transfer.write_failed) { // no other try writes it
                    fail(out.full() ? "the disk is full: free some space on " + path_utf8(part.root_path()) + ", then resume the download"
                                    : "cannot write to " + path_utf8(part));
                    break;
                }
                last_error = transfer.bad_status ? "unexpected HTTP " + std::to_string(status) + " for a range request"
                                                 : std::string(curl_easy_strerror(code));
                const bool unreachable = code == CURLE_COULDNT_RESOLVE_HOST || code == CURLE_COULDNT_RESOLVE_PROXY || code == CURLE_COULDNT_CONNECT ||
                                         code == CURLE_OPERATION_TIMEDOUT || code == CURLE_RECV_ERROR || code == CURLE_SEND_ERROR ||
                                         code == CURLE_GOT_NOTHING || code == CURLE_PARTIAL_FILE || code == CURLE_SSL_CONNECT_ERROR;
                const auto now  = std::chrono::steady_clock::now();
                const auto wait = retries.after(unreachable, now);
                if (!wait) { break; }
                for (const auto until = now + *wait; std::chrono::steady_clock::now() < until && !abort && !interrupt_;) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }
            if (ok) {
                {
                    std::lock_guard lock(meta_mutex);
                    done[index] = 1;
                }
                save_meta(false);
            } else if (!interrupt_) {
                fail(last_error.empty() ? "download failed" : last_error); // no-op once another failure ended it
            }
        }
        curl_slist_free_all(headers);
    };

    const int connections = std::clamp(hooks_.connections ? hooks_.connections() : 8, 1, 32);
    std::uint64_t pending = 0;
    for (const char flag : done) { pending += flag == 0 ? 1 : 0; }
    const auto threads = static_cast<std::size_t>(std::min<std::uint64_t>(pending, static_cast<std::uint64_t>(connections)));
    std::vector<std::thread> pool;
    try {
        pool.reserve(threads);
        for (std::size_t i = 0; i < threads; ++i) { pool.emplace_back(worker); }
    } catch (const std::exception& error) {
        // A thread that fails to start ends the file as a failed chunk does: the started workers see `abort` and
        // stop, and are joined below. Left to unwind, the vector would destroy joinable threads (std::terminate).
        fail(std::string("cannot start a download thread: ") + error.what());
    }
    for (std::thread& thread : pool) { thread.join(); }
    save_meta(true);
    bool complete = std::all_of(done.begin(), done.end(), [](char flag) { return flag != 0; });
    if (complete && !out.finish()) {
        // The bytes may sit in the system's cache only: not installed (the partial file and its record stay).
        complete = false;
        if (failure.empty()) { failure = "cannot write " + path_utf8(part) + " to the disk (the final flush failed)"; }
    }
    if (!complete && !interrupt_) {
        std::lock_guard lock(mutex_); // list() reads it under the lock
        file.error = failure.empty() ? "download failed" : failure;
    }
    return complete && !interrupt_;
}

void Downloads::save_locked() const {
    Json jobs = Json::array();
    std::vector<std::pair<const DownloadJob*, bool>> all; // the job, and whether it is retired (no longer listed)
    for (const auto& job : jobs_) { all.emplace_back(job.get(), false); }
    for (const auto& job : retired_) { all.emplace_back(job.get(), true); }
    for (const auto& [job, hidden] : all) {
        Json files = Json::array();
        for (const auto& file : job->files) {
            files.push_back({{"path", file->path},
                             {"bytes", file->bytes},
                             {"sha256", file->sha256 ? Json(*file->sha256) : Json(nullptr)},
                             {"git_blob", file->git_blob ? Json(*file->git_blob) : Json(nullptr)},
                             {"done", file->done.load()},
                             {"state", file->state},
                             {"error", file->error ? Json(*file->error) : Json(nullptr)}});
        }
        jobs.push_back({{"id", job->id},
                        {"repo", job->repo},
                        {"revision", job->revision},
                        {"dest_dir", path_utf8(job->dest_dir)},
                        {"target_dir", path_utf8(job->target_dir)},
                        {"replace", job->replace},
                        {"state", job->state},
                        {"error", job->error ? Json(*job->error) : Json(nullptr)},
                        {"created_at", job->created_at},
                        {"finished_at", job->finished_at ? Json(*job->finished_at) : Json(nullptr)},
                        {"finish_seq", job->finish_seq},
                        {"hidden", hidden},
                        {"files", files}});
    }
    if (hooks_.save_state) { hooks_.save_state(jobs); }
}

void Downloads::load() {
    const Json jobs = hooks_.load_state ? hooks_.load_state() : Json::array();
    if (!jobs.is_array()) { return; }
    for (const Json& value : jobs) {
        // A row that is no object (a null, a number) is not a job: the others still are.
        if (!value.is_object()) { continue; }
        auto job        = std::make_unique<DownloadJob>();
        job->id         = json_or<std::string>(value, "id", new_id());
        const auto same = [&job](const std::unique_ptr<DownloadJob>& other) { return other->id == job->id; };
        if (std::any_of(jobs_.begin(), jobs_.end(), same) || std::any_of(retired_.begin(), retired_.end(), same)) {
            continue; // listed already (restore)
        }
        job->repo       = json_or<std::string>(value, "repo", "");
        job->revision   = json_or<std::string>(value, "revision", "main");
        job->dest_dir   = utf8_path(json_or<std::string>(value, "dest_dir", ""));
        job->target_dir = utf8_path(json_or<std::string>(value, "target_dir", ""));
        job->replace    = json_or<bool>(value, "replace", false);
        job->state      = json_or<std::string>(value, "state", "queued");
        if (value.contains("error") && value["error"].is_string()) { job->error = value["error"].get<std::string>(); }
        job->created_at = json_or<std::int64_t>(value, "created_at", now_ms());
        if (value.contains("finished_at") && value["finished_at"].is_number()) {
            job->finished_at = value["finished_at"].get<std::int64_t>();
        }
        // A job the launcher stopped in the middle continues.
        if (job->state == "running" || job->state == "verifying") { job->state = "queued"; }
        job->finish_seq = json_or<std::uint64_t>(value, "finish_seq", 0);
        finish_counter_ = std::max(finish_counter_, job->finish_seq);
        const Json files = json_or<Json>(value, "files", Json::array());
        std::set<std::string> destinations; // a file twice in a job is its first only (see create())
        for (const Json& f : files.is_array() ? files : Json::array()) {
            if (!f.is_object()) { continue; }
            auto file   = std::make_unique<DownloadFile>();
            file->path  = json_or<std::string>(f, "path", "");
            file->bytes = json_or<std::uint64_t>(f, "bytes", 0);
            if (f.contains("sha256") && f["sha256"].is_string()) { file->sha256 = f["sha256"].get<std::string>(); }
            if (f.contains("git_blob") && f["git_blob"].is_string()) { file->git_blob = f["git_blob"].get<std::string>(); }
            file->done  = json_or<std::uint64_t>(f, "done", 0);
            file->state = json_or<std::string>(f, "state", "queued");
            if (file->state == "downloading" || file->state == "verifying") { file->state = "queued"; }
            if (f.contains("error") && f["error"].is_string()) { file->error = f["error"].get<std::string>(); }
            if (!file->path.empty() && safe_relative(file->path) &&
                destinations.insert(path_identity(job->target_dir / utf8_path(file->path))).second) {
                job->files.push_back(std::move(file));
            }
        }
        if (valid_repo_id(job->repo) && !job->target_dir.empty()) {
            // A job removed from the list after it finished stays as the record of what it installed.
            if (json_or<bool>(value, "hidden", false) && job->state == "done") {
                retired_.push_back(std::move(job));
            } else {
                jobs_.push_back(std::move(job));
            }
        }
    }
}

} // namespace infernix::launcher
