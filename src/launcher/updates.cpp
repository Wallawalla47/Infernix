#include "launcher/updates.h"

#include "launcher/args.h"
#include "launcher/downloads.h"
#include "launcher/hf_hub.h"
#include "launcher/process.h"
#include "launcher/sha256.h"

#include <curl/curl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <functional>
#include <iterator>
#include <memory>
#include <random>
#include <regex>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace infernix::launcher {
namespace {

constexpr const char* kReleaseApi = "https://api.github.com/repos/Wallawalla47/Infernix/releases/latest";
constexpr auto kModelCheckEvery   = std::chrono::hours(6);
constexpr auto kReleaseCheckEvery = std::chrono::hours(6);
constexpr auto kFailedCheckEvery  = std::chrono::minutes(10); // a check that reached nothing: the network may be late

std::vector<std::uint64_t> version_parts(std::string_view version) {
    std::vector<std::uint64_t> parts;
    std::size_t start = 0;
    while (start <= version.size()) {
        const std::size_t dot = version.find('.', start);
        const std::string part(version.substr(start, dot == std::string_view::npos ? std::string_view::npos : dot - start));
        try {
            parts.push_back(std::stoull(part));
        } catch (const std::exception&) { parts.push_back(0); }
        if (dot == std::string_view::npos) { break; }
        start = dot + 1;
    }
    return parts;
}

struct DownloadTarget {
    std::ofstream* out = nullptr;
    std::uint64_t* done = nullptr;
    std::mutex* mutex = nullptr;
    const std::atomic<bool>* cancel = nullptr;
    std::function<void()> progress;                       // tells the listeners the byte count moved
    std::chrono::steady_clock::time_point last_publish{}; // throttles it
};

size_t write_file(char* data, size_t size, size_t count, void* user) {
    auto* target = static_cast<DownloadTarget*>(user);
    const size_t bytes = size * count;
    target->out->write(data, static_cast<std::streamsize>(bytes));
    if (!*target->out) { return 0; }
    std::lock_guard lock(*target->mutex);
    *target->done += bytes;
    return bytes;
}

int download_progress(void* user, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto* target = static_cast<DownloadTarget*>(user);
    const auto now = std::chrono::steady_clock::now();
    if (target->progress && now - target->last_publish >= std::chrono::seconds(1)) {
        target->last_publish = now;
        target->progress();
    }
    return target->cancel->load() ? 1 : 0;
}

// Whether the zip is the one that was checked: its SHA-256 when the release gave one, else the size it listed.
// `cancelled` is set when `cancel` stopped the read (the answer is then false but is no mismatch).
bool zip_matches(const std::filesystem::path& zip, const Json& asset, const std::atomic<bool>& cancel, bool& cancelled) {
    cancelled = false;
    if (asset.is_object() && asset.contains("sha256") && asset["sha256"].is_string()) {
        const std::optional<std::string> digest = sha256_file(zip, nullptr, cancel);
        cancelled                               = !digest && cancel.load();
        return digest && *digest == asset["sha256"].get<std::string>();
    }
    const std::uint64_t listed = asset.is_object() ? asset.value("bytes", std::uint64_t{0}) : 0;
    if (listed == 0) { return true; }
    std::error_code error;
    const std::uintmax_t got = std::filesystem::file_size(zip, error);
    return !error && got == listed;
}

bool writable(const std::filesystem::path& dir) {
    // A name of its own, created only if nothing is there: a file of the user's is never opened, truncated or removed.
    static std::atomic<std::uint64_t> sequence{0};
    std::random_device device;
    const std::filesystem::path probe =
        dir / (".infernix-update-write-test-" + std::to_string(device()) + "-" + std::to_string(sequence.fetch_add(1)));
    std::error_code ignored;
    if (std::filesystem::exists(probe, ignored)) { return false; }
    {
        std::ofstream out(probe, std::ios::binary);
        if (!out) { return false; }
    }
    std::filesystem::remove(probe, ignored);
    return true;
}

// The folder of an unpacked release that holds infernix-launcher.
std::optional<std::filesystem::path> release_root(const std::filesystem::path& dir) {
    std::error_code error;
    for (auto it = std::filesystem::recursive_directory_iterator(dir, error);
         it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
        if (error) { break; }
        if (it.depth() > 3) {
            it.disable_recursion_pending();
            continue;
        }
        const std::string name = lower(path_utf8(it->path().filename()));
        if (name == "infernix-launcher.exe" || name == "infernix-launcher") { return it->path().parent_path(); }
    }
    return std::nullopt;
}

} // namespace

std::vector<std::string> restart_arguments(std::vector<std::string> arguments) {
    for (std::size_t i = 0; i + 1 < arguments.size();) {
        const std::string& option = arguments[i];
        if (option == "--take-over") {
            // The old launcher stops that process on exit. Never adopt a replacement at its port.
            arguments.erase(arguments.begin() + i, arguments.begin() + i + 2);
            continue;
        }
        const bool path = option == "--data-dir" || option == "--serve" || option == "--ui-dir";
        ++i;
        if (!path && option != "--host" && option != "--port") { continue; } // takes no value
        if (path) { arguments[i] = path_utf8(std::filesystem::absolute(utf8_path(arguments[i]))); }
        ++i;
    }
    return arguments;
}

std::vector<std::string> prepare_update_rollback(const std::filesystem::path& release,
                                                 const std::filesystem::path& install,
                                                 const std::filesystem::path& backup) {
    std::error_code error;
    std::filesystem::remove_all(backup, error);
    if (error) { throw std::runtime_error("cannot clear " + path_utf8(backup) + ": " + error_text(error)); }
    std::filesystem::create_directories(backup, error);
    if (error) { throw std::runtime_error("cannot create " + path_utf8(backup) + ": " + error_text(error)); }
    std::vector<std::string> added;
    for (std::filesystem::recursive_directory_iterator it(release, error), end; !error && it != end;
         it.increment(error)) {
        if (!it->is_regular_file()) { continue; }
        const std::filesystem::path relative = std::filesystem::relative(it->path(), release);
        const std::filesystem::path installed = install / relative;
        if (!std::filesystem::is_regular_file(installed)) {
            std::string name = path_utf8(relative);
            std::replace(name.begin(), name.end(), '/', '\\');
            added.push_back(std::move(name));
            continue;
        }
        std::filesystem::create_directories((backup / relative).parent_path(), error);
        if (!error) {
            std::filesystem::copy_file(installed, backup / relative, std::filesystem::copy_options::overwrite_existing,
                                       error);
        }
        if (error) {
            throw std::runtime_error("cannot back up " + path_utf8(installed) + " before the update: " + error_text(error));
        }
    }
    if (error) { throw std::runtime_error("cannot read the release at " + path_utf8(release) + ": " + error_text(error)); }
    return added;
}

std::string update_hand_over_script(const UpdateHandOver& h) {
    const auto batch = [](const std::string& text) {
        std::string out;
        for (const char c : text) {
            out.push_back(c);
            if (c == '%') { out.push_back('%'); }
        }
        return out;
    };
    const std::string system = "\"%SystemRoot%\\System32\\"; // cmd expands it: not through batch()
    // /IS /IT /IM: every file of the release. Robocopy leaves out one of the installed file's size and write time (its
    // "same", "tweaked" and, by the change time alone, "modified" files), which would leave two versions mixed.
    // An older Windows 10's does not know /IM and refuses the line (exit code 16, nothing copied): then once more without it.
    const auto copy = [&](const std::string& from) {
        const auto line = [&](const char* modified) {
            return system + "robocopy.exe\"" +
                   batch(" \"" + from + "\" \"" + h.install + "\" /E /IS /IT" + modified + " /R:" + std::to_string(h.retries) + " /W:" +
                         std::to_string(h.wait_seconds) + " /NFL /NDL /NJH /NJS /NP >nul");
        };
        return line(" /IM") + "\r\nif errorlevel 16 " + line("") + "\r\n";
    };
    std::string script =
        "@echo off\r\n"
        + system + "chcp.com\" 65001>nul\r\n" // the file is UTF-8, which cmd reads only in code page 65001
        "rem Infernix update: written by infernix-launcher\r\n"
        "set \"PID=" + std::to_string(h.wait_pid) + "\"\r\n"
        ":wait\r\n"
        + system + "tasklist.exe\" /FI \"PID eq %PID%\" /NH 2>nul | " + system + "find.exe\" \" %PID% \" >nul\r\n"
        "if not errorlevel 1 (\r\n"
        "  " + system + "timeout.exe\" /t 1 /nobreak >nul\r\n"
        "  goto wait\r\n"
        ")\r\n" +
        copy(h.release) +
        "if errorlevel 8 goto rollback\r\n" +
        batch("rmdir /s /q \"" + h.backup + "\" 2>nul") + "\r\n";
    if (!h.unpacked.empty()) { script += batch("rmdir /s /q \"" + h.unpacked + "\" 2>nul") + "\r\n"; }
    if (!h.zip.empty()) { script += batch("del /f /q \"" + h.zip + "\" 2>nul") + "\r\n"; }
    if (!h.start_new.empty()) { script += batch(h.start_new) + "\r\n"; }
    script += "exit /b 0\r\n"
              ":rollback\r\n" +
              copy(h.backup) +
              "set \"ROLLBACK=%ERRORLEVEL%\"\r\n";
    for (const std::string& added : h.added) {
        script += batch("del /f /q \"" + h.install + "\\" + added + "\" 2>nul") + "\r\n";
        script += batch("if exist \"" + h.install + "\\" + added + "\" goto broken") + "\r\n";
    }
    script += "if %ROLLBACK% GEQ 8 goto broken\r\n";
    if (!h.failed_note.empty()) { script += ">" + batch("\"" + h.failed_note + "\"") + " echo " + h.version + "\r\n"; }
    if (!h.start_old.empty()) { script += batch(h.start_old) + "\r\n"; }
    script += "exit /b 1\r\n:broken\r\n";
    if (!h.failed_note.empty()) {
        script += ">" + batch("\"" + h.failed_note + "\"") + " echo " + h.version + " rollback failed - backup retained\r\n";
    }
    script += "exit /b 2\r\n";
    return script;
}

std::optional<std::string> take_failed_update(const std::filesystem::path& note) {
    std::string version;
    {
        std::ifstream in(note, std::ios::binary);
        if (!in) { return std::nullopt; }
        std::getline(in, version);
    }
    std::error_code ignored;
    std::filesystem::remove(note, ignored);
    return trim(version);
}

std::optional<std::string> release_version(std::string_view build_or_tag) {
    static const std::regex pattern(R"((\d{4}\.\d{2}\.\d{2}(?:\.\d+)?))");
    std::match_results<std::string_view::const_iterator> match;
    if (!std::regex_search(build_or_tag.begin(), build_or_tag.end(), match, pattern)) { return std::nullopt; }
    return match[1].str();
}

int compare_versions(std::string_view a, std::string_view b) {
    std::vector<std::uint64_t> left = version_parts(a), right = version_parts(b);
    const std::size_t size = std::max(left.size(), right.size());
    left.resize(size, 0);
    right.resize(size, 0);
    for (std::size_t i = 0; i < size; ++i) {
        if (left[i] != right[i]) { return left[i] < right[i] ? -1 : 1; }
    }
    return 0;
}

bool is_windows_release_asset(std::string_view name) {
    // The name becomes the download's file name in the updates folder.
    static const std::regex pattern(R"(infernix-[A-Za-z0-9._-]+-windows-x64\.zip)");
    return std::regex_match(name.begin(), name.end(), pattern);
}

std::optional<Json> parse_release(const std::string& body) {
    const Json release = Json::parse(body, nullptr, false);
    if (!release.is_object()) { return std::nullopt; }
    Json asset        = nullptr;
    const Json assets = json_or<Json>(release, "assets", Json::array());
    if (assets.is_array()) {
        for (const Json& candidate : assets) {
            const std::string name = json_or<std::string>(candidate, "name", "");
            if (!is_windows_release_asset(name)) { continue; }
            const std::string digest = json_or<std::string>(candidate, "digest", "");
            asset = {{"name", name},
                     {"bytes", json_or<std::uint64_t>(candidate, "size", 0)},
                     {"sha256", digest.starts_with("sha256:") ? Json(digest.substr(7)) : Json(nullptr)},
                     {"url", json_or<std::string>(candidate, "browser_download_url", "")}};
            break;
        }
    }
    const std::string tag = json_or<std::string>(release, "tag_name", "");
    // A release is its tag: an object without one is no release, and does not replace the last that was read.
    if (tag.empty()) { return std::nullopt; }
    return Json{{"tag", tag},
                {"version", release_version(tag).value_or(tag)},
                {"published_at", json_or<std::string>(release, "published_at", "")},
                {"notes", json_or<std::string>(release, "body", "")},
                {"url", json_or<std::string>(release, "html_url", "")},
                {"asset", asset}};
}

// --- Models ----------------------------------------------------------------------------------

ModelUpdates::ModelUpdates(Hooks hooks) : hooks_(std::move(hooks)) {
    worker_ = std::thread([this] { run(); });
}

ModelUpdates::~ModelUpdates() { shutdown(); }

void ModelUpdates::shutdown() {
    {
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        stopping_ = true;
    }
    cancel_ = true;
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
}

Json ModelUpdates::state() const {
    std::lock_guard lock(mutex_);
    return {{"checked_at", checked_at_ ? Json(*checked_at_) : Json(nullptr)},
            {"checking", checking_},
            {"updates", updates_},
            {"error", error_ ? Json(*error_) : Json(nullptr)}};
}

void ModelUpdates::check() {
    {
        std::lock_guard lock(mutex_);
        check_requested_ = true;
    }
    cv_.notify_all();
}

std::optional<Json> ModelUpdates::update_for(const std::string& job_id) const {
    std::lock_guard lock(mutex_);
    for (const Json& update : updates_) {
        if (update.value("job_id", "") == job_id) { return update; }
    }
    return std::nullopt;
}

void ModelUpdates::run() {
    // A first look two minutes after start, then every six hours (or when asked).
    auto next = std::chrono::steady_clock::now() + std::chrono::minutes(2);
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        cv_.wait_until(lock, next, [this] { return stopping_ || check_requested_; });
        if (stopping_) { break; }
        check_requested_ = false;
        checking_        = true;
        lock.unlock();
        if (hooks_.changed) { hooks_.changed(state()); }
        const bool reached = check_now();
        lock.lock();
        checking_ = false;
        next      = std::chrono::steady_clock::now() + (reached ? std::chrono::minutes(kModelCheckEvery) : kFailedCheckEvery);
        lock.unlock();
        if (hooks_.changed) { hooks_.changed(state()); }
        lock.lock();
    }
}

bool ModelUpdates::check_now() {
    const Json jobs = hooks_.jobs ? hooks_.jobs() : Json::array();
    // What is installed in each repository's folder: for each file path, the newest finished download of it (a later
    // download of some of a repository's files leaves the others to the earlier one), and the newest finished job,
    // which names the folder's update.
    struct Place {
        Json newest_job;
        std::string target_dir;                // as the newest job spells it
        std::map<std::string, Json> installed; // path -> the file's record (bytes, sha256, git_blob)
    };
    // By the folder itself, not its spelling: one installation reached as `D:\Models\x` and `d:/models/./x` is one.
    std::map<std::pair<std::string, std::string>, Place> places;
    std::vector<const Json*> done;
    for (const Json& job : jobs) {
        if (job.value("state", "") == "done") { done.push_back(&job); }
    }
    // In the order the jobs finished (their sequence number: a wall clock set back would put an older download after a
    // newer one); jobs saved before it was recorded (0) keep their list order, first.
    std::stable_sort(done.begin(), done.end(), [](const Json* a, const Json* b) {
        return a->value("finish_seq", std::uint64_t{0}) < b->value("finish_seq", std::uint64_t{0});
    });
    for (const Json* job : done) {
        const std::string target = job->value("target_dir", "");
        Place& place = places[std::make_pair(job->value("repo", ""), path_identity(utf8_path(target)))];
        place.newest_job = *job;
        place.target_dir = target;
        for (const Json& file : job->value("files", Json::array())) {
            // A file the job skipped as already there was never checked against this revision's: it says nothing of
            // what is installed (the next job that fetches it does).
            if (file.value("state", "") == "skipped" && place.installed.contains(file.value("path", ""))) { continue; }
            place.installed[file.value("path", "")] = file;
        }
    }
    // The records outlive the files: what was deleted since is not installed, and "updating" it would download it again.
    // A repository of which nothing is left is not looked up.
    for (auto place = places.begin(); place != places.end();) {
        std::erase_if(place->second.installed, [&](const auto& file) {
            const std::filesystem::path path = utf8_path(place->second.target_dir) / utf8_path(file.first);
            if (hooks_.on_disk) { return !hooks_.on_disk(path); }
            std::error_code unreadable;
            return !std::filesystem::exists(path, unreadable);
        });
        place = place->second.installed.empty() ? places.erase(place) : std::next(place);
    }
    Json updates = Json::array();
    Json previous;
    {
        std::lock_guard lock(mutex_);
        previous = updates_;
    }
    std::optional<std::string> error;
    bool answered = places.empty();
    const std::string token = hooks_.token ? hooks_.token() : std::string();
    for (const auto& [key, place] : places) {
        if (cancel_) { return true; } // the launcher is stopping: the result would not be shown
        try {
            const HfListing listing = hooks_.list_files ? hooks_.list_files(key.first, &cancel_)
                                                        : hf_list_files(key.first, token, &cancel_);
            answered = true;
            Json files          = Json::array();
            Json missing        = Json::array(); // installed files the revision no longer lists (moved, renamed or removed)
            std::uint64_t bytes = 0;
            for (const auto& [path, known] : place.installed) {
                const auto it = std::find_if(listing.files.begin(), listing.files.end(),
                                             [&](const HfFile& remote) { return remote.path == path; });
                if (it == listing.files.end()) {
                    // Not deleted or fetched under another name for the user: shown, to be reconciled by hand.
                    missing.push_back(path);
                    continue;
                }
                // Like with like: an LFS file by its SHA-256, a file kept in git by its blob id, else (or besides) by
                // its size. When no digest of the same kind is on both sides (a file moved between git and LFS) an equal
                // size proves nothing: the file is offered, and the update that fetches it records what it is.
                const Json known_sha  = known.value("sha256", Json(nullptr));
                const Json known_blob = known.value("git_blob", Json(nullptr));
                const bool comparable = (it->sha256 && known_sha.is_string()) ||
                                        (!it->sha256 && it->git_blob && known_blob.is_string());
                const bool identity_changed =
                    (it->sha256 && known_sha.is_string() && *it->sha256 != known_sha.get<std::string>()) ||
                    (!it->sha256 && it->git_blob && known_blob.is_string() && *it->git_blob != known_blob.get<std::string>());
                const bool unverifiable = (it->sha256 || it->git_blob) && !comparable;
                if (identity_changed || unverifiable || it->size != known.value("bytes", std::uint64_t{0})) {
                    files.push_back({{"path", path}, {"bytes", it->size}, {"change", "changed"}});
                    bytes += it->size;
                }
            }
            if (files.empty() && missing.empty()) { continue; }
            updates.push_back({{"job_id", place.newest_job.value("id", "")},
                               {"repo", key.first},
                               {"target_dir", place.target_dir},
                               {"revision", place.newest_job.value("revision", "")},
                               {"latest_revision", listing.revision},
                               {"files", files},
                               {"missing_upstream", missing},
                               {"bytes", bytes}});
        } catch (const std::exception& failure) {
            // A repository that could not be asked keeps what was found for the same download.
            error = failure.what();
            for (const Json& update : previous) {
                if (update.value("repo", "") == key.first && update.value("job_id", "") == place.newest_job.value("id", "")) {
                    updates.push_back(update);
                }
            }
        }
    }
    std::lock_guard lock(mutex_);
    updates_    = updates;
    error_      = error;
    checked_at_ = now_ms();
    return answered;
}

// --- Infernix --------------------------------------------------------------------------------

namespace {

constexpr const char* kFailedNote = "update-not-installed.txt"; // in the work folder

} // namespace

void remove_update_leftovers(const std::filesystem::path& work_dir) {
    std::error_code error;
    const auto written = std::filesystem::last_write_time(work_dir / "apply-update.bat", error);
    if (!error && std::filesystem::file_time_type::clock::now() - written < std::chrono::minutes(10)) { return; }
    std::vector<std::filesystem::path> spent;
    for (std::filesystem::directory_iterator entry(work_dir, error), end; !error && entry != end; entry.increment(error)) {
        std::string name = path_utf8(entry->path().filename());
        std::error_code unreadable;
        const std::filesystem::file_type type = entry->symlink_status(unreadable).type(); // a link is not followed
        if (type == std::filesystem::file_type::regular) {
            if (name.ends_with(".part")) { name.resize(name.size() - 5); }
            if (is_windows_release_asset(name)) { spent.push_back(entry->path()); }
        } else if (type == std::filesystem::file_type::directory && name.starts_with("infernix-") && name.size() > 9 &&
                   name.find_first_not_of("0123456789.", 9) == std::string::npos) {
            spent.push_back(entry->path());
        }
    }
    for (const std::filesystem::path& path : spent) { std::filesystem::remove_all(path, error); }
}

InfernixUpdate::InfernixUpdate(Options options) : options_(std::move(options)) {
    remove_update_leftovers(options_.work_dir);
    if (const std::optional<std::string> version = take_failed_update(options_.work_dir / kFailedNote)) {
        install_failure_ = "Infernix " + (version->empty() ? std::string("update") : *version) +
                           " was not installed: a file in " + path_utf8(options_.install_dir) +
                           " could not be replaced, so the previous version was put back. Close every program that runs "
                           "from that folder (infernix-serve started by hand, infernix in a terminal), then update again.";
    }
    worker_ = std::thread([this] { run(); });
}

InfernixUpdate::~InfernixUpdate() { shutdown(); }

void InfernixUpdate::shutdown() {
    {
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        stopping_ = true;
    }
    cancel_ = true;
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
}

std::optional<std::string> InfernixUpdate::install_failure() const {
    std::lock_guard lock(mutex_);
    return install_failure_;
}

Json InfernixUpdate::state() const {
#ifdef _WIN32
    // The folder probe (a file made and removed) runs before the lock: the download's progress takes the same lock
    // per chunk, and every publish asks for the state.
    const bool install_dir_writable = writable(options_.install_dir);
#else
    const bool install_dir_writable = false;
#endif
    std::lock_guard lock(mutex_);
    return state_locked(install_dir_writable);
}

Json InfernixUpdate::state_locked(bool install_dir_writable) const {
    const std::optional<std::string> current = release_version(options_.build_id);
    std::optional<std::string> blocked;
#ifndef _WIN32
    (void)install_dir_writable;
    blocked = "Infernix releases are Windows builds; on Linux, update from the source.";
#else
    if (!latest_.is_null() && latest_["asset"].is_null()) {
        blocked = "The latest release has no Windows zip.";
    } else if (!install_dir_writable) {
        blocked = "The launcher's folder (" + path_utf8(options_.install_dir) + ") cannot be written.";
    }
#endif
    const bool newer = !latest_.is_null() && current &&
                       compare_versions(latest_.value("version", ""), *current) > 0;
    // Whether this build and the release could be compared at all: a git build with no release number cannot.
    const bool comparable = !latest_.is_null() && current.has_value();
    Json progress = nullptr;
    if (phase_ == "downloading" || phase_ == "ready") { progress = {{"done", done_}, {"total", total_}}; }
    return {{"current", options_.build_id},
            {"current_version", current ? Json(*current) : Json(nullptr)},
            {"latest", latest_},
            {"newer", newer},
            {"comparable", comparable},
            {"staged_version", phase_ == "ready" ? Json(staged_version_) : Json(nullptr)},
            {"blocked", blocked ? Json(*blocked) : Json(nullptr)},
            {"state", phase_},
            {"progress", progress},
            {"checked_at", checked_at_ ? Json(*checked_at_) : Json(nullptr)},
            {"install_failure", install_failure_ ? Json(*install_failure_) : Json(nullptr)},
            {"error", error_ ? Json(*error_) : Json(nullptr)}};
}

void InfernixUpdate::publish() {
    if (options_.changed) { options_.changed(state()); }
}

void InfernixUpdate::check() {
    {
        std::lock_guard lock(mutex_);
        check_requested_ = true;
    }
    cv_.notify_all();
}

void InfernixUpdate::download() {
    {
        std::lock_guard lock(mutex_);
        if (latest_.is_null() || !latest_["asset"].is_object()) { throw std::runtime_error("there is no release to download"); }
        if (phase_ == "downloading" || phase_ == "installing") { return; }
        // The asset and the release it belongs to, as the user saw them: the transfer fetches these whatever a later
        // check learns.
        requested_asset_    = latest_["asset"];
        requested_version_  = latest_.value("version", "update");
        phase_ = "downloading"; // reserve the staged ZIP before waking the worker
        download_requested_ = true;
        cancel_             = false;
        install_failure_.reset();
    }
    cv_.notify_all();
}

void InfernixUpdate::run() {
    auto next = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        cv_.wait_until(lock, next, [this] { return stopping_ || check_requested_ || download_requested_; });
        if (stopping_) { break; }
        // An exception ends one action, not the launcher: the phase says so.
        try {
            if (download_requested_) {
                download_requested_ = false;
                lock.unlock();
                download_now();
                lock.lock();
                continue;
            }
            check_requested_ = false;
            if (phase_ == "downloading" || phase_ == "installing") {
                // The deadline is past: asked again at once it would return at once, for as long as the install runs.
                next = std::chrono::steady_clock::now() + std::chrono::minutes(1);
                continue;
            }
            lock.unlock();
            check_now();
            lock.lock();
            next = std::chrono::steady_clock::now() + (error_ ? kFailedCheckEvery : std::chrono::minutes(kReleaseCheckEvery));
        } catch (const std::exception& failure) {
            if (!lock.owns_lock()) { lock.lock(); }
            phase_ = "failed";
            error_ = std::string("the update stopped: ") + failure.what();
            next   = std::chrono::steady_clock::now() + kReleaseCheckEvery;
        }
    }
}

void InfernixUpdate::check_now() {
    {
        std::lock_guard lock(mutex_);
        if (phase_ == "downloading" || phase_ == "installing") { return; }
        if (phase_ != "ready") { phase_ = "checking"; }
    }
    publish();
    const HttpResult result = http_get(kReleaseApi, "", 30, &cancel_);
    std::filesystem::path stale_zip;
    {
        std::lock_guard lock(mutex_);
        checked_at_ = now_ms();
        if (phase_ == "checking") { phase_ = "idle"; }
        if (!result.error.empty() || result.status != 200) {
            error_ = !result.error.empty() ? "cannot reach GitHub: " + result.error
                     : result.status == 403 || result.status == 429
                         ? "GitHub answers only so many requests an hour from one address (HTTP " + std::to_string(result.status) +
                               "): check again later"
                         : "GitHub answered HTTP " + std::to_string(result.status);
        } else if (std::optional<Json> release = parse_release(result.body)) {
            // A zip that is ready belongs to the release it was fetched for: when the latest release is another (or
            // its asset is), the zip is dropped, so that what is confirmed and what is installed cannot differ.
            if (phase_ == "ready" && (release->value("version", "") != staged_version_ || release->value("asset", Json(nullptr)) != staged_asset_)) {
                stale_zip = zip_;
                zip_.clear();
                staged_version_.clear();
                staged_asset_ = nullptr;
                phase_        = "idle";
            }
            latest_ = std::move(*release);
            error_.reset();
        } else {
            error_ = "unreadable release: GitHub's answer is not a release (no tag name)";
        }
    }
    if (!stale_zip.empty()) {
        std::error_code ignored;
        std::filesystem::remove(stale_zip, ignored);
    }
    publish();
}

void InfernixUpdate::download_now() {
    std::string url, name;
    std::optional<std::string> sha;
    std::uint64_t listed = 0; // the asset's size by the release
    Json asset;               // what was asked for (download()), not what the latest check says now
    std::string version;
    {
        std::lock_guard lock(mutex_);
        asset   = requested_asset_; // an object: download() accepts nothing else
        version = requested_version_;
        url     = json_or<std::string>(asset, "url", "");
        name    = json_or<std::string>(asset, "name", "update.zip");
        if (asset.contains("sha256") && asset["sha256"].is_string()) { sha = asset["sha256"].get<std::string>(); }
        phase_ = "downloading";
        zip_.clear(); // nothing is staged while another is fetched
        staged_version_.clear();
        staged_asset_ = nullptr;
        done_         = 0;
        total_        = json_or<std::uint64_t>(asset, "bytes", 0);
        listed        = total_;
        error_.reset();
    }
    publish();
    std::error_code ignored;
    std::filesystem::create_directories(options_.work_dir, ignored);
    const std::filesystem::path part = options_.work_dir / (name + ".part");
    const std::filesystem::path zip  = options_.work_dir / name;
    std::string failure;
    {
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), &curl_easy_cleanup);
        DownloadTarget target{&out, &done_, &mutex_, &cancel_, [this] { publish(); }, std::chrono::steady_clock::now()};
        if (!out || !curl) {
            failure = "cannot write " + path_utf8(part);
        } else {
            curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
            curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
            curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
            curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
            curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "infernix-launcher");
            curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 30L);
            curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, 16384L);
            curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, 60L);
            curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
#ifdef _WIN32
            curl_easy_setopt(curl.get(), CURLOPT_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_NATIVE_CA));
#endif
            curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_file);
            curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &target);
            curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
            curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, download_progress);
            curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &target);
            const CURLcode code = curl_easy_perform(curl.get());
            long status         = 0;
            curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
            if (code != CURLE_OK || status != 200) {
                failure = code != CURLE_OK ? std::string(curl_easy_strerror(code)) : "HTTP " + std::to_string(status);
            }
        }
    }
    if (failure.empty()) {
        // The release's SHA-256, else (an older release) at least the size it lists, so a transfer cut short is not
        // installed. The read ends when the launcher stops, and says so (it is no mismatch).
        bool cancelled = false;
        if (!zip_matches(part, asset, cancel_, cancelled)) {
            if (cancelled) {
                failure = "the launcher was stopping";
            } else if (sha) {
                failure = "the download does not match the release's SHA-256";
            } else {
                std::error_code size_error;
                const std::uintmax_t got = std::filesystem::file_size(part, size_error);
                failure = "the download has " + std::to_string(size_error ? 0 : got) + " bytes, the release lists " +
                          std::to_string(listed);
            }
        }
    }
    if (failure.empty()) {
        std::filesystem::rename(part, zip, ignored);
        if (ignored) { failure = "cannot rename " + path_utf8(part) + ": " + error_text(ignored); }
    } else {
        std::filesystem::remove(part, ignored);
    }
    {
        std::lock_guard lock(mutex_);
        if (failure.empty()) {
            phase_          = "ready";
            zip_            = zip;
            staged_version_ = version; // the release the zip was fetched for, whatever a check has learnt since
            staged_asset_   = asset;
        } else {
            phase_ = "failed";
            error_ = "the update could not be downloaded: " + failure;
        }
    }
    publish();
}

void InfernixUpdate::install() {
#ifndef _WIN32
    throw std::runtime_error("Infernix releases are Windows builds; on Linux, update from the source");
#else
    std::filesystem::path zip;
    std::string version;
    Json asset;
    {
        std::lock_guard lock(mutex_);
        if (phase_ != "ready" || zip_.empty()) { throw std::runtime_error("download the update first"); }
        zip     = zip_;
        version = staged_version_; // the release the zip is, not the latest the last check saw
        asset   = staged_asset_;
        phase_  = "installing";
    }
    publish();
    try {
        hand_over_to_script(zip, version, asset);
    } catch (const std::exception& error) {
        {
            std::lock_guard lock(mutex_);
            phase_ = "failed";
            error_ = error.what();
        }
        publish();
        throw;
    }
#endif
}

#ifdef _WIN32
void InfernixUpdate::hand_over_to_script(const std::filesystem::path& zip, const std::string& version, const Json& asset) {
    const auto fail = [](const std::string& message) { throw std::runtime_error(message); };
    // The file that is unpacked is the file that was checked: it sat in the work folder since (a restore, a cleaner or
    // the user can replace it), so it is checked again now.
    {
        bool cancelled = false;
        if (!zip_matches(zip, asset, cancel_, cancelled)) {
            fail(cancelled ? "the update was stopped while the zip was being checked"
                           : "the downloaded zip changed after it was checked: download the update again");
        }
    }
    // Unpack with Windows' own tar (bsdtar reads zip).
    const std::filesystem::path unpacked = options_.work_dir / ("infernix-" + version);
    std::error_code ignored;
    std::filesystem::remove_all(unpacked, ignored);
    std::filesystem::create_directories(unpacked, ignored);
    wchar_t system[MAX_PATH];
    const UINT length = GetSystemDirectoryW(system, MAX_PATH);
    const std::filesystem::path tar = std::filesystem::path(std::wstring(system, length)) / L"tar.exe";
    const std::optional<CaptureResult> unpack =
        run_capture(tar, {"-xf", path_utf8(zip), "-C", path_utf8(unpacked)}, std::chrono::minutes(10));
    if (!unpack || unpack->exit_code != 0) {
        fail("the release zip could not be unpacked" + (unpack ? ": " + trim(unpack->output) : std::string()));
    }
    const std::optional<std::filesystem::path> root = release_root(unpacked);
    if (!root) { fail("the release zip holds no infernix-launcher.exe"); }

    // The hand-over: the files the release replaces are copied aside first (DR-002); the script waits for this process
    // to exit, copies the release over the install folder (copy, not mirror: the memory file, logs and chats stay) and
    // starts the new launcher, or on a failed copy restores the old files and starts the old launcher.
    const std::filesystem::path backup = options_.work_dir / ("rollback-" + version);
    UpdateHandOver hand_over;
    hand_over.added = prepare_update_rollback(*root, options_.install_dir, backup);
    const std::string target = path_utf8(options_.install_dir);
    // The line before the arguments leaves cmd outside its quotes.
    const std::string arguments =
        options_.restart_args.empty() ? std::string() : " " + batch_command_line(options_.restart_args);
    hand_over.wait_pid  = GetCurrentProcessId();
    hand_over.release   = path_utf8(*root);
    hand_over.install   = target;
    hand_over.backup    = path_utf8(backup);
    hand_over.start_new = "start \"\" /D \"" + target + "\" \"" + target + "\\infernix-launcher.exe\"" + arguments;
    hand_over.start_old   = hand_over.start_new; // the same file, restored
    hand_over.version     = version;
    hand_over.unpacked    = path_utf8(unpacked);
    hand_over.zip         = path_utf8(zip);
    hand_over.failed_note = path_utf8(options_.work_dir / kFailedNote);
    const std::string script = update_hand_over_script(hand_over);
    const std::filesystem::path script_path = options_.work_dir / "apply-update.bat";
    write_file_atomic(script_path, script);
    const std::filesystem::path cmd = std::filesystem::path(std::wstring(system, length)) / L"cmd.exe";
    if (!spawn_detached_command_line(cmd, cmd_batch_command_line(path_utf8(cmd), path_utf8(script_path)))) {
        fail("cannot start the update script");
    }
}
#endif

} // namespace infernix::launcher
