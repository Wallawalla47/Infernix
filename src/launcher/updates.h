#pragma once

// Updates. Models: the Hugging Face repositories downloaded through the launcher are checked for
// a newer revision whose files changed (on demand and every 6 hours); an update downloads the
// changed files into the same folder and replaces the installed ones once all of them are here. Infernix: this build against the latest GitHub release of
// Wallawalla47/Infernix; an update downloads the release's Windows zip (checked against GitHub's
// SHA-256 digest), and installing it hands over to a small script that waits for the launcher to
// exit, copies the new program files over the old ones (the memory file, logs and chats stay) and
// starts the launcher again with the same arguments; a copy that fails restores the old files and
// starts the old launcher (update_hand_over_script).

#include "launcher/hf_hub.h"
#include "launcher/util.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace infernix::launcher {

// "2026.10.18" from a build id or tag ("windows-2026.10.18-174-g52bcb024-dirty",
// "windows-2026.10.09.2"); nullopt when there is none.
[[nodiscard]] std::optional<std::string> release_version(std::string_view build_or_tag);
// Release versions compared part by part (2026.10.09.2 > 2026.10.09); <0, 0, >0.
[[nodiscard]] int compare_versions(std::string_view a, std::string_view b);
// Whether a release asset is Infernix's Windows zip ("infernix-<version>-windows-x64.zip") with a
// name that is safe as a file name: letters, digits, '.', '_' and '-' only.
[[nodiscard]] bool is_windows_release_asset(std::string_view name);
// GitHub's latest-release answer as the update state shows it: {tag, version, published_at, notes,
// url, asset} with asset {name, bytes, sha256, url} or null when there is no Windows zip. A field
// that is absent or null (a release without notes, an asset GitHub did not hash) reads as empty;
// nullopt when `body` is not a JSON object.
[[nodiscard]] std::optional<Json> parse_release(const std::string& body);

// The Infernix update's hand-over (DR-002): the files a release replaces are copied aside first, so a copy that fails
// part-way (a locked file) can be rolled back and the old launcher started again, never leaving a mixed install.
// prepare_update_rollback copies the installed version of every file under `release` that `install` already holds into
// `backup` (same relative paths) and returns the release's files `install` does not hold yet (relative, '\'-separated):
// the files a rollback removes. Throws std::runtime_error when a copy fails (nothing is handed over then).
[[nodiscard]] std::vector<std::string> prepare_update_rollback(const std::filesystem::path& release,
                                                               const std::filesystem::path& install,
                                                               const std::filesystem::path& backup);

struct UpdateHandOver {
    std::uint32_t wait_pid = 0;           // the launcher the script waits for
    std::string release, install, backup; // folders (UTF-8)
    std::vector<std::string> added;       // prepare_update_rollback's result
    std::string start_new;                // the command line that starts the updated launcher ("" in tests)
    std::string start_old;                // the same for the launcher a rollback restores ("" in tests)
    std::string version;                  // the release's version, letters, digits, '.' and '-' only
    std::string failed_note;              // the file a rollback leaves, holding `version` (take_failed_update; "": none)
    std::string unpacked, zip;            // the fetched release, removed once it is installed ("": none)
    int retries      = 10;                // robocopy /R and /W for each copy
    int wait_seconds = 2;
};

// The hand-over script (cmd, UTF-8): waits for `wait_pid` to exit, copies the release over the install folder (copy,
// not mirror: the memory file, logs and chats stay), and on success drops the backup and starts the new launcher; on
// failure restores the backup, removes the added files, leaves the note, starts the old launcher and exits 1. An incomplete rollback exits 2 with the backup intact and no restart.
// It calls Windows' own tools by their full paths: another `find` or `timeout` first in PATH (Git's) would end the wait early.
[[nodiscard]] std::string update_hand_over_script(const UpdateHandOver& hand_over);

// Removes what earlier updates left in the work folder: release zips (and unfinished ones) and unpacked releases, by the
// names the launcher gives them. A rollback folder stays: after a failed copy it can be the only whole copy of the old
// install. Does nothing while a hand-over script written in the last ten minutes may still be copying.
void remove_update_leftovers(const std::filesystem::path& work_dir);

// The note a rolled-back update left (UpdateHandOver::failed_note), read once: the version that was not installed.
[[nodiscard]] std::optional<std::string> take_failed_update(const std::filesystem::path& note);

// The launcher's command-line arguments (without the program) as the updated launcher gets them: it starts in the
// install folder, so the folders and files they name (--data-dir, --serve, --ui-dir) are made absolute here, against the
// folder this launcher was started in.
[[nodiscard]] std::vector<std::string> restart_arguments(std::vector<std::string> arguments);

class ModelUpdates {
public:
    struct Hooks {
        std::function<Json()> jobs;            // the download jobs (Downloads::list())
        // A repository's files on `main`; the Hub's listing when absent. May throw std::runtime_error.
        std::function<HfListing(const std::string& repo, const std::atomic<bool>* cancel)> list_files;
        // Whether a downloaded file is still in its folder; the disk's answer when absent.
        std::function<bool(const std::filesystem::path& file)> on_disk;
        std::function<std::string()> token;    // Hugging Face token
        std::function<void(const Json&)> changed;
    };

    explicit ModelUpdates(Hooks hooks);
    ~ModelUpdates();

    [[nodiscard]] Json state() const;
    // Starts a check now (returns at once; `changed` reports the result).
    void check();
    // The update for a download job, if any: {repo, target_dir, latest_revision, files[path]}. The files are those
    // listed at latest_revision whose installed copy differs; applying it downloads exactly them from that revision
    // (not from whatever `main` is by then). A folder's installed files are the newest download of each path over all
    // finished downloads of the repository into it, so a partial update does not hide the files it left alone; a file
    // that is no longer there (deleted with its model, or by hand) is not installed.
    [[nodiscard]] std::optional<Json> update_for(const std::string& job_id) const;
    void shutdown();

private:
    void run();
    bool check_now(); // false: no repository answered

    Hooks hooks_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool check_requested_ = false;
    bool checking_        = false;
    bool stopping_        = false;
    std::atomic<bool> cancel_{false}; // set by shutdown: a check in progress ends at once
    std::optional<std::int64_t> checked_at_;
    std::optional<std::string> error_;
    Json updates_ = Json::array();
    std::thread worker_;
};

class InfernixUpdate {
public:
    struct Options {
        std::string build_id;                  // this launcher's build
        std::filesystem::path install_dir;     // the launcher's folder
        std::filesystem::path work_dir;        // where the zip and the unpacked release go
        std::vector<std::string> restart_args; // the launcher's command-line arguments
        std::function<void(const Json&)> changed;
    };

    explicit InfernixUpdate(Options options);
    ~InfernixUpdate();

    [[nodiscard]] Json state() const;
    // Why the update that started this launcher again was not installed, if one was not.
    [[nodiscard]] std::optional<std::string> install_failure() const;
    void check();
    // Downloads the latest release's zip (throws std::runtime_error when there is nothing to get).
    void download();
    // Unpacks the downloaded zip and starts the hand-over script; the caller then exits.
    void install();
    void shutdown();

private:
    void run();
    void check_now();
    void download_now();
#ifdef _WIN32
    // Checks and unpacks `zip`, copies the installed files aside and starts the script that installs the release. Throws.
    void hand_over_to_script(const std::filesystem::path& zip, const std::string& version, const Json& asset);
#endif
    [[nodiscard]] Json state_locked(bool install_dir_writable) const;
    void publish();

    Options options_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_        = false;
    bool check_requested_ = true;
    bool download_requested_ = false;
    std::string phase_    = "idle"; // idle checking downloading ready installing failed
    std::optional<std::int64_t> checked_at_;
    std::optional<std::string> error_;
    std::optional<std::string> install_failure_; // until the next download is asked for
    Json latest_ = nullptr;
    // What a download fetches, fixed when it was asked for (a check that runs meanwhile may learn another release).
    Json requested_asset_ = nullptr;
    std::string requested_version_;
    // The verified zip that is ready to install, and the release and asset it is: a newer release invalidates it.
    std::filesystem::path zip_;
    std::string staged_version_;
    Json staged_asset_ = nullptr;
    std::uint64_t done_  = 0;
    std::uint64_t total_ = 0;
    std::atomic<bool> cancel_{false};
    std::thread worker_;
};

} // namespace infernix::launcher
