#pragma once

// Hugging Face downloads into a folder the user chose: one job per repository, run one at a time
// in order. Each file arrives in fixed-size chunks over several connections into `<file>.part`,
// with the finished chunks recorded beside it, so a pause, a restart of the launcher or a dropped
// connection resumes where it stopped; a finished file is checked against its LFS SHA-256 and
// renamed into place. Jobs persist in the launcher's memory file (through Hooks).

#include "launcher/hf_hub.h"
#include "launcher/util.h"
#include "serve/keep_awake.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace infernix::launcher {

// How often a range of a download is asked for again. A server that answers wrongly gets six tries, a minute in all; one that cannot be
// reached (the connection is down) an hour from its first failure on, and an answer ends that hour, a wrong one too.
class DownloadRetries {
public:
    // How long to wait after a failure that ended at `now`; nothing: the file fails.
    [[nodiscard]] std::optional<std::chrono::seconds> after(bool unreachable, std::chrono::steady_clock::time_point now) noexcept;

private:
    int answers_ = 0, outages_ = 0;
    std::chrono::steady_clock::time_point out_since_;
};

// The folder a LoRA adapter repository downloads into: "owner--name". Every adapter's files have the same names and
// adapters of one rank and module set the same sizes, so two owners' adapters of the same name need folders of their
// own (a second would otherwise be taken as the first's files already there).
[[nodiscard]] inline std::string adapter_folder_name(const std::string& repo) {
    const std::size_t slash = repo.find('/');
    return slash == std::string::npos ? repo : repo.substr(0, slash) + "--" + repo.substr(slash + 1);
}

// A path as a comparison key: two spellings of one location (separators, `.` and `..`, links, and case where the
// filesystem ignores it: Windows) give the same string; case-distinct names on a case-sensitive filesystem do not.
[[nodiscard]] std::string path_identity(const std::filesystem::path& path);

struct DownloadFile {
    std::string path;
    std::uint64_t bytes = 0;
    std::optional<std::string> sha256;   // an LFS file's
    std::optional<std::string> git_blob; // a file kept in git itself: its blob id
    std::atomic<std::uint64_t> done{0};
    // queued downloading verifying staged done failed paused skipped. `staged`: an update's file, downloaded and
    // checked but still beside its final path (`<file>.part`): an update replaces its files only once all are staged.
    std::string state = "queued";
    std::optional<std::string> error;
};

struct DownloadJob {
    std::string id;
    std::string repo;
    std::string revision;
    std::filesystem::path dest_dir;   // the folder the user chose
    std::filesystem::path target_dir; // dest_dir, or dest_dir/<repo name>
    // An update of the folder `target_dir` (which is exactly dest_dir): its files are fetched again and replace the
    // installed ones all together, once every one is downloaded and checked.
    bool replace = false;
    std::vector<std::unique_ptr<DownloadFile>> files;
    std::string state = "queued"; // queued running paused verifying done failed cancelled
    std::optional<std::string> error;
    std::int64_t created_at = 0;
    std::optional<std::int64_t> finished_at;
    double speed_bps = 0.0;
    // An update's staged files are being installed: past the point where a pause or cancel can still stop it.
    bool committing = false;
    // The order the jobs finished in (1, 2, ...; 0 for a job that has not, or one saved before this was recorded): what
    // the update check takes as "installed later" instead of a wall clock that can go back.
    std::uint64_t finish_seq = 0;
};

class Downloads {
public:
    struct Hooks {
        // The repository's files at a revision ("main" or a commit id); the Hub's listing when absent.
        std::function<HfListing(const std::string& repo, const std::string& revision)> list_files;
        std::function<std::string()> token;
        std::function<int()> connections;
        std::function<bool()> verify;
        // Whether the PC is kept awake while a job runs (absent: it is not). Asked as each job starts.
        std::function<bool()> keep_awake;
        // Why an update's files cannot be replaced now ("<alias> is loaded from that folder..."), or empty: asked just
        // before the staged files are installed, since a model may have started during the transfer.
        std::function<std::string(const std::filesystem::path& target_dir)> in_use;
        // A job finished: its folder should be scanned (and added to the model folders).
        std::function<void(const std::filesystem::path& dest_dir, const std::filesystem::path& target_dir,
                           const std::string& repo)>
            finished;
        // A job failed (the reason).
        std::function<void(const std::string& repo, const std::string& error)> failed;
        // The job list after any change (and once a second while one runs).
        std::function<void(const Json& jobs)> changed;
        // The persisted queue: read once at construction, written after every change.
        std::function<Json()> load_state;
        std::function<void(const Json& jobs)> save_state;
    };

    explicit Downloads(Hooks hooks);
    ~Downloads();

    [[nodiscard]] Json list() const;
    // Queues a job from a DownloadRequest; throws std::invalid_argument / std::runtime_error. A job whose files
    // overlap those another unfinished job holds is refused (each file's `.part` and its record belong to one job).
    // `revision` (optional) pins the files to a commit; `replace` makes it an update in place of `dest_dir`.
    Json create(const Json& request);
    void pause(const std::string& id);
    void resume(const std::string& id);
    // Once the job's files are being installed (an update's last step) a pause or cancel is too late and changes
    // nothing: the job ends `done`.
    void cancel(const std::string& id);
    // Forgets a finished job. A just-cancelled one is waited for (up to 10 s) until its worker has let go of it;
    // false when the job is still active or still owned, and so stays.
    bool remove(const std::string& id);
    // Every finished download's record, listed or removed from the list: what is installed where (the update check).
    [[nodiscard]] Json provenance() const;
    // The bytes a download of `files` (names in the repository) at `revision` into `target_dir` still has to fetch:
    // what is not already installed or held as validated partial chunks; what enqueueing checks the free space with.
    [[nodiscard]] Json estimate(const Json& request);
    [[nodiscard]] bool active() const;
    void shutdown();
    // Adds the saved jobs that are not listed: the file that holds them was read after the start.
    void restore();

private:
    // create() and estimate(): the request's plan; `estimate_only` stops before anything is queued.
    Json plan(const Json& request, bool estimate_only);
    [[nodiscard]] std::optional<Json> installed_record(const std::string& repo, const std::filesystem::path& target_dir,
                                                       const std::string& path) const;
    void run();
    void run_job(DownloadJob& job);
    // An update's staged files replace the installed ones, all or none (an empty string: done; else why not).
    std::string commit_staged(DownloadJob& job);
    // Whether another job that still has work to do holds `final_path` (as a file it downloads or has staged).
    [[nodiscard]] bool held_by_other_locked(const std::filesystem::path& final_path, const DownloadJob& self) const;
    bool download_file(DownloadJob& job, DownloadFile& file, const std::filesystem::path& final_path);
    void save_locked() const;
    void load();
    [[nodiscard]] Json job_json_locked(const DownloadJob& job) const;
    [[nodiscard]] DownloadJob* find_locked(const std::string& id);
    void notify();

    Hooks hooks_;
    serve::KeepAwake keep_awake_{std::chrono::seconds(30)}; // between one job and the next
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::unique_ptr<DownloadJob>> jobs_;
    std::deque<std::unique_ptr<DownloadJob>> retired_; // done jobs removed from the list: installed-file provenance
    std::atomic<bool> interrupt_{false}; // the running job was paused, cancelled or the launcher stops
    std::string running_id_;
    std::uint64_t finish_counter_ = 0; // the last finish_seq given
    bool stopping_ = false;
    std::thread worker_;
    std::thread reporter_;
};

} // namespace infernix::launcher
