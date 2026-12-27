#include "launcher/store.h"

#include "launcher/sha256.h"

#include <algorithm>
#include <set>
#include <random>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#else
#include <unistd.h>
#endif

namespace infernix::launcher {
namespace {

constexpr int kSchema = 1;

unsigned long process_id() {
#ifdef _WIN32
    return GetCurrentProcessId();
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

std::filesystem::path home_dir() {
#ifdef _WIN32
    if (const wchar_t* profile = _wgetenv(L"USERPROFILE")) { return profile; }
#else
    if (const char* home = std::getenv("HOME")) { return home; }
#endif
    return std::filesystem::current_path();
}

struct MemoryFile {
    Json value       = Json::object();
    bool found       = false; // `value` is from the file or its backup
    bool unreadable  = false; // the one that counts could not be read: `value` may be older than it
    bool damaged     = false; // the file was no JSON object and is now beside it
    bool backup_used = false;
};

// The memory file, or (when it is missing or not valid JSON) the previous one each save keeps beside it
// (write_file_atomic's backup), or defaults. A file that cannot be read is neither: the backup then only stands in.
MemoryFile read_memory(const std::filesystem::path& path, const std::chrono::milliseconds patience) {
    MemoryFile out;
    // False when the text is no JSON object.
    const auto take = [&out](const std::string& text) {
        Json value;
        try {
            value = Json::parse(text);
        } catch (const Json::exception&) { return false; }
        if (!value.is_object()) { return false; }
        out.value = std::move(value);
        out.found = true;
        return true;
    };
    const FileRead file = read_file_state(path, patience);
    if (file.state == FileState::Read) {
        if (take(file.text)) { return out; }
        // Not valid JSON, or valid JSON of another shape. Keep the file for the user, and take the backup.
        std::error_code failed;
        std::filesystem::path aside = path;
        aside += ".unreadable";
        std::filesystem::rename(path, aside, failed);
        out.unreadable = static_cast<bool>(failed); // not kept yet, so not written over
        out.damaged    = !failed;
    }
    out.unreadable                     = out.unreadable || file.state == FileState::Unreadable;
    const std::filesystem::path backup = backup_path(path);
    const FileRead previous            = read_file_state(backup, patience);
    if (previous.state == FileState::Read && take(previous.text)) { out.backup_used = true; }
    out.unreadable = out.unreadable || previous.state == FileState::Unreadable;
    return out;
}

// A list whose entries are told apart by their "id": the API keys and the download jobs.
bool records(const Json& list) {
    return list.is_array() && std::all_of(list.begin(), list.end(), [](const Json& entry) {
        return entry.is_object() && entry.contains("id") && entry["id"].is_string();
    });
}

// `disk` with what changed from `base` to `mine`: objects member by member, lists of records record by record,
// anything else whole.
Json with_edits(Json disk, const Json& base, const Json& mine) {
    if (mine == base) { return disk; }
    if (disk.is_object() && base.is_object() && mine.is_object()) {
        for (const auto& [name, value] : base.items()) {
            if (!mine.contains(name)) { disk.erase(name); }
        }
        for (const auto& [name, value] : mine.items()) {
            const bool was = base.contains(name);
            if (was && base[name] == value) { continue; }
            if (!disk.contains(name)) {
                disk[name] = value;
                continue;
            }
            // Not there at the start but on disk (a start without a backup): only what it holds is a change.
            const Json before = was ? base[name]
                                : value.is_object() ? Json::object()
                                : value.is_array() ? Json::array()
                                                   : Json();
            disk[name] = with_edits(disk[name], before, value);
        }
        return disk;
    }
    if (!records(disk) || !records(base) || !records(mine)) { return mine; }
    const auto find = [](const Json& list, const Json& id) {
        return std::find_if(list.begin(), list.end(), [&](const Json& entry) { return entry["id"] == id; });
    };
    Json out = Json::array();
    for (const Json& entry : disk) { // removed since the start: gone from the disk's list too
        if (find(base, entry["id"]) == base.end() || find(mine, entry["id"]) != mine.end()) { out.push_back(entry); }
    }
    for (const Json& entry : mine) {
        const auto was = find(base, entry["id"]);
        if (was != base.end() && *was == entry) { continue; }
        const auto here =
            std::find_if(out.begin(), out.end(), [&](const Json& other) { return other["id"] == entry["id"]; });
        if (here == out.end()) {
            out.push_back(entry);
        } else {
            *here = with_edits(*here, was == base.end() ? Json::object() : *was, entry);
        }
    }
    return out;
}

int clamp_int(const Json& value, int low, int high, int fallback) {
    if (!value.is_number()) { return fallback; }
    const double number = value.get<double>();
    if (!(number >= low && number <= high)) { return fallback; }
    return static_cast<int>(number);
}

void apply_settings(Settings& s, const Json& j) {
    const auto text = [&](const char* key, std::string& target) {
        if (j.contains(key) && j[key].is_string()) { target = j[key].get<std::string>(); }
    };
    const auto flag = [&](const char* key, bool& target) {
        if (j.contains(key) && j[key].is_boolean()) { target = j[key].get<bool>(); }
    };
    const auto number = [&](const char* key, int& target, int low, int high) {
        if (j.contains(key)) { target = clamp_int(j[key], low, high, target); }
    };
    text("host", s.host);
    number("port", s.port, 1, 65535);
    flag("cors", s.cors);
    flag("allow_remote_admin", s.allow_remote_admin);
    text("serve_executable", s.serve_executable);
    if (j.contains("model_dirs") && j["model_dirs"].is_array()) {
        std::vector<std::string> dirs;
        for (const Json& dir : j["model_dirs"]) {
            if (!dir.is_string()) { continue; }
            const std::string path = trim(dir.get<std::string>());
            if (!path.empty() && std::find(dirs.begin(), dirs.end(), path) == dirs.end()) { dirs.push_back(path); }
        }
        s.model_dirs = std::move(dirs);
    }
    number("scan_depth", s.scan_depth, 0, 6);
    text("download_dir", s.download_dir);
    number("child_port", s.child_port, 0, 65535);
    number("drain_timeout_s", s.drain_timeout_s, 0, 86400);
    number("load_timeout_s", s.load_timeout_s, 10, 86400);
    number("stop_timeout_s", s.stop_timeout_s, 5, 3600);
    number("idle_unload_min", s.idle_unload_min, 0, 100000);
    if (j.contains("model_routes") && j["model_routes"].is_array()) {
        std::vector<ModelRoute> routes;
        for (const Json& route : j["model_routes"]) {
            const std::string pattern = trim(json_or<std::string>(route, "pattern", ""));
            const std::string target  = trim(json_or<std::string>(route, "target", ""));
            if (!pattern.empty() && !target.empty()) { routes.push_back({pattern, target}); }
        }
        s.model_routes = std::move(routes);
    }
    flag("pin_loaded", s.pin_loaded);
    flag("llamacpp_api", s.llamacpp_api);
    if (j.contains("unknown_model") && j["unknown_model"].is_string()) {
        const std::string policy = j["unknown_model"].get<std::string>();
        if (policy == "loaded" || policy == "reject") { s.unknown_model = policy; }
    }
    if (j.contains("default_model")) {
        const Json& value = j["default_model"];
        if (value.is_null() || (value.is_string() && value.get<std::string>().empty())) {
            s.default_model.reset();
        } else if (value.is_string()) {
            s.default_model = value.get<std::string>();
        }
    }
    flag("autoload", s.autoload);
    number("download_connections", s.download_connections, 1, 32);
    flag("verify_downloads", s.verify_downloads);
    flag("open_browser", s.open_browser);
    flag("persist_prefix_cache", s.persist_prefix_cache);
    flag("keep_awake", s.keep_awake);
    if (j.contains("log_dir") && j["log_dir"].is_string()) { s.log_dir = trim(j["log_dir"].get<std::string>()); }
    flag("log_bodies", s.log_bodies);
    flag("watchdog", s.watchdog);
    flag("restart_on_failure", s.restart_on_failure);
    number("hang_timeout_s", s.hang_timeout_s, 10, 3600);
    number("stall_timeout_s", s.stall_timeout_s, 0, 86400);
    number("load_ram_floor_mib", s.load_ram_floor_mib, 0, 262144);
    // The token: the file stores it as given; the API takes it write-only ("" clears).
    text("hf_token", s.hf_token);
    s.hf_token = trim(s.hf_token);
}

Json api_key_json(const ApiKey& key, bool with_hash) {
    Json j = {{"id", key.id},
              {"name", key.name},
              {"prefix", key.prefix},
              {"scope", key.scope},
              {"created_at", key.created_at},
              {"last_used_at", key.last_used_at ? Json(*key.last_used_at) : Json(nullptr)}};
    if (with_hash) { j["hash"] = key.hash; }
    return j;
}

Json settings_file_json(const Settings& s) {
    Json j = settings_to_json(s);
    j.erase("hf_token_set");
    j.erase("hf_token_source");
    j["hf_token"] = s.hf_token;
    Json keys     = Json::array();
    for (const ApiKey& key : s.api_keys) { keys.push_back(api_key_json(key, true)); }
    j["api_keys"] = keys;
    return j;
}

// The keys as the memory file holds them (with their hashes).
std::vector<ApiKey> read_api_keys(const Json& settings) {
    std::vector<ApiKey> keys;
    for (const Json& value : settings.value("api_keys", Json::array())) {
        ApiKey key;
        key.id         = json_or<std::string>(value, "id", "");
        key.name       = json_or<std::string>(value, "name", "");
        key.hash       = json_or<std::string>(value, "hash", "");
        key.prefix     = json_or<std::string>(value, "prefix", "");
        key.scope      = json_or<std::string>(value, "scope", "api") == "admin" ? "admin" : "api";
        key.created_at = json_or<std::int64_t>(value, "created_at", 0);
        if (value.contains("last_used_at") && value["last_used_at"].is_number_integer()) {
            key.last_used_at = value["last_used_at"].get<std::int64_t>();
        }
        if (!key.id.empty() && key.hash.size() == 64) { keys.push_back(std::move(key)); }
    }
    return keys;
}

} // namespace

bool load_settings_changed(const Settings& before, const Settings& after) {
    return before.serve_executable != after.serve_executable || before.model_dirs != after.model_dirs ||
           before.scan_depth != after.scan_depth || before.child_port != after.child_port ||
           before.load_timeout_s != after.load_timeout_s || before.stop_timeout_s != after.stop_timeout_s ||
           before.load_ram_floor_mib != after.load_ram_floor_mib || before.persist_prefix_cache != after.persist_prefix_cache ||
           before.keep_awake != after.keep_awake || before.watchdog != after.watchdog;
}

Json settings_to_json(const Settings& s) {
    return {
        {"host", s.host},
        {"port", s.port},
        {"api_keys",
         [&] {
             Json keys = Json::array();
             for (const ApiKey& key : s.api_keys) { keys.push_back(api_key_json(key, false)); }
             return keys;
         }()},
        {"cors", s.cors},
        {"allow_remote_admin", s.allow_remote_admin},
        {"serve_executable", s.serve_executable},
        {"model_dirs", s.model_dirs},
        {"scan_depth", s.scan_depth},
        {"download_dir", s.download_dir},
        {"child_port", s.child_port},
        {"drain_timeout_s", s.drain_timeout_s},
        {"load_timeout_s", s.load_timeout_s},
        {"stop_timeout_s", s.stop_timeout_s},
        {"idle_unload_min", s.idle_unload_min},
        {"model_routes",
         [&] {
             Json routes = Json::array();
             for (const ModelRoute& route : s.model_routes) {
                 routes.push_back({{"pattern", route.pattern}, {"target", route.target}});
             }
             return routes;
         }()},
        {"pin_loaded", s.pin_loaded},
        {"llamacpp_api", s.llamacpp_api},
        {"unknown_model", s.unknown_model},
        {"default_model", s.default_model ? Json(*s.default_model) : Json(nullptr)},
        {"autoload", s.autoload},
        {"download_connections", s.download_connections},
        {"verify_downloads", s.verify_downloads},
        {"hf_token_set", !s.hf_token.empty()},
        // Where downloads take their token from: the saved setting, HF_TOKEN / HUGGING_FACE_HUB_TOKEN,
        // the Hugging Face login file, or "none" (never the value itself).
        {"hf_token_source",
         [&] {
             const std::string source = effective_hf_token(s.hf_token).source;
             return source.empty() ? std::string("none") : source;
         }()},
        {"open_browser", s.open_browser},
        {"persist_prefix_cache", s.persist_prefix_cache},
        {"keep_awake", s.keep_awake},
        {"log_dir", s.log_dir},
        {"log_bodies", s.log_bodies},
        {"watchdog", s.watchdog},
        {"restart_on_failure", s.restart_on_failure},
        {"hang_timeout_s", s.hang_timeout_s},
        {"stall_timeout_s", s.stall_timeout_s},
        {"load_ram_floor_mib", s.load_ram_floor_mib},
    };
}

std::filesystem::path user_data_dir() {
#ifdef _WIN32
    PWSTR local = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &local))) {
        std::filesystem::path base(local);
        CoTaskMemFree(local);
        return base / "Infernix" / "launcher";
    }
    if (local != nullptr) { CoTaskMemFree(local); }
    return home_dir() / "AppData" / "Local" / "Infernix" / "launcher";
#else
    // XDG says a relative XDG_CONFIG_HOME is invalid: it would put the profile under whatever directory the
    // launcher happens to start in.
    if (const char* config = std::getenv("XDG_CONFIG_HOME");
        config != nullptr && *config != '\0' && std::filesystem::path(config).is_absolute()) {
        return std::filesystem::path(config) / "infernix" / "launcher";
    }
    return home_dir() / ".config" / "infernix" / "launcher";
#endif
}

bool writable_dir(const std::filesystem::path& dir) {
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    // Unique to this process: a second launcher probing the same folder at once must not find the first one's file
    // held open and take that for a folder it cannot write.
    const std::filesystem::path probe =
        dir / (".infernix-launcher-write-test." + std::to_string(process_id()));
    {
        std::ofstream out(probe, std::ios::binary | std::ios::trunc);
        if (!out) { return false; }
        out << "ok";
        if (!out) { return false; }
    }
    std::filesystem::remove(probe, error);
    return true;
}

DataDirChoice choose_data_dir() {
    const std::filesystem::path beside = executable_dir();
    if (writable_dir(beside)) { return {beside, false}; }
    return {user_data_dir(), true};
}

Store::Store(std::filesystem::path data_dir) : data_dir_(std::move(data_dir)) {
    std::error_code ignored;
    std::filesystem::create_directories(data_dir_, ignored);
    load();
}

std::filesystem::path Store::memory_file() const { return data_dir_ / kMemoryFile; }

void Store::load() {
    std::unique_lock lock(mutex_);
    const MemoryFile memory = read_memory(memory_file(), kFilePatience);
    if (memory.damaged) {
        std::fprintf(stderr, "launcher: %s was not a JSON object; moved aside\n", path_utf8(memory_file()).c_str());
    }
    if (memory.backup_used) {
        std::fprintf(stderr, "launcher: %s used\n", path_utf8(backup_path(memory_file())).c_str());
    }
    apply_locked(memory.value);
    if (memory.unreadable) {
        held_      = true;
        held_base_ = state_locked();
        // Said once; the launcher's event log takes it (take_save_failure).
        save_failure_ = "cannot read " + path_utf8(memory_file()) +
                        " (another program holds it, or it may not be read): "
                        "it is left as it is, and changes made meanwhile are written once it can be read";
        return;
    }
    // First run: write the file so the user can find and back it up.
    if (!std::filesystem::exists(memory_file())) { save(lock); }
}

bool Store::take_up_locked() {
    if (!held_) { return true; }
    const MemoryFile memory = read_memory(memory_file(), {});
    if (memory.unreadable) { return false; }
    const Json mine = state_locked();
    // Nothing on disk any more: what is in memory is all there is.
    Json merged = memory.found ? with_edits(memory.value, held_base_, mine) : mine;
    // The end of the last key closes remote management (remove_api_key), also one removed while the others were unknown.
    const auto keys = [](const Json& state) {
        const Json settings = state.value("settings", Json::object());
        return settings.is_object() ? settings.value("api_keys", Json::array()).size() : 0;
    };
    if (memory.found && keys(memory.value) != 0 && keys(merged) == 0) { merged["settings"]["allow_remote_admin"] = false; }
    apply_locked(merged);
    held_      = false;
    held_base_ = Json();
    taken_up_  = true;
    return true;
}

bool Store::keys_unknown() const {
    std::lock_guard lock(mutex_);
    return held_ && settings_.api_keys.empty();
}

bool Store::take_up() {
    std::unique_lock lock(mutex_);
    if (held_ && std::chrono::steady_clock::now() >= next_read_) {
        next_read_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        if (take_up_locked()) {
            save(lock);
            lock.lock();
        }
    }
    return std::exchange(taken_up_, false);
}

void Store::apply_locked(const Json& memory) {
    settings_ = Settings{};
    models_.clear();
    last_model_.reset();
    artifacts_.clear();
    former_.clear();
    const Json settings = memory.value("settings", Json::object());
    apply_settings(settings_, settings);
    if (settings.is_object()) { settings_.api_keys = read_api_keys(settings); }
    const Json models = memory.value("models", Json::object());
    if (models.is_object()) {
        for (const auto& [key, value] : models.items()) {
            if (!value.is_object()) { continue; }
            StoredModelConfig config;
            if (value.contains("name") && value["name"].is_string()) { config.name = value["name"].get<std::string>(); }
            if (value.contains("alias") && value["alias"].is_string()) {
                config.alias         = value["alias"].get<std::string>();
                config.alias_settled = value.contains("alias_settled") && value["alias_settled"] == true;
            }
            config.listed = json_or<bool>(value, "listed", true);
            if (value.contains("args") && value["args"].is_array()) {
                Args args;
                for (const Json& arg : value["args"]) {
                    if (arg.is_string()) { args.push_back(arg.get<std::string>()); }
                }
                config.args = std::move(args);
            }
            for (const Json& variable : value.value("env", Json::array())) {
                const std::string name = json_or<std::string>(variable, "name", "");
                if (!name.empty()) { config.env.emplace_back(name, json_or<std::string>(variable, "value", "")); }
            }
            if (value.contains("idle_unload_min") && value["idle_unload_min"].is_number_integer()) {
                // Checked before it narrows to int: 2^32 minutes must not become 0 (never).
                const std::int64_t minutes = value["idle_unload_min"].get<std::int64_t>();
                if (minutes >= 0 && minutes <= 100000) { config.idle_unload_min = static_cast<int>(minutes); }
            }
            if (value.contains("updated_at") && value["updated_at"].is_number_integer()) {
                config.updated_at = value["updated_at"].get<std::int64_t>();
            }
            // A named configuration without its name or args is unusable.
            if (is_named_config(key) && (!config.name || !config.args)) { continue; }
            models_[key] = std::move(config);
        }
    }
    if (memory.contains("last_model") && memory["last_model"].is_string()) {
        last_model_ = memory["last_model"].get<std::string>();
    }
    if (const Json artifacts = memory.value("artifacts", Json::object()); artifacts.is_object()) {
        for (const auto& [key, value] : artifacts.items()) {
            if (value.is_object()) {
                artifacts_[key] = {json_or<std::string>(value, "path", ""), json_or<std::string>(value, "family", "")};
            }
        }
    }
    if (const Json former = memory.value("former_ids", Json::object()); former.is_object()) {
        for (const auto& [key, value] : former.items()) {
            if (value.is_string()) { former_[key] = value.get<std::string>(); }
        }
    }
    downloads_ = memory.value("downloads", Json::array());
    if (!downloads_.is_array()) { downloads_ = Json::array(); }
}

Settings Store::settings() const {
    std::lock_guard lock(mutex_);
    return settings_;
}

bool Store::patch_settings(const Json& patch) {
    // A number outside its range is refused, not ignored while the save answers success.
    static constexpr struct { const char* key; int low, high; } kRanges[] = {
        {"port", 1, 65535},          {"scan_depth", 0, 6},        {"child_port", 0, 65535},
        {"drain_timeout_s", 0, 86400}, {"load_timeout_s", 10, 86400}, {"stop_timeout_s", 5, 3600},
        {"idle_unload_min", 0, 100000}, {"download_connections", 1, 32}, {"hang_timeout_s", 10, 3600},
        {"stall_timeout_s", 0, 86400}, {"load_ram_floor_mib", 0, 262144}};
    for (const auto& range : kRanges) {
        if (!patch.is_object() || !patch.contains(range.key)) { continue; }
        const Json& value = patch[range.key];
        if (!value.is_number_integer() || value.get<std::int64_t>() < range.low || value.get<std::int64_t>() > range.high) {
            throw std::invalid_argument(std::string(range.key) + " is a whole number from " + std::to_string(range.low) +
                                        " to " + std::to_string(range.high));
        }
    }
    std::unique_lock lock(mutex_);
    const Settings before = settings_;
    apply_settings(settings_, patch);
    const bool restart = before.host != settings_.host || before.port != settings_.port || before.cors != settings_.cors ||
                         before.allow_remote_admin != settings_.allow_remote_admin;
    save(lock);
    return restart;
}

void Store::update_settings(const std::function<void(Settings&)>& change) {
    std::unique_lock lock(mutex_);
    change(settings_);
    save(lock);
}

std::optional<StoredModelConfig> Store::model_config(const std::string& key) const {
    std::lock_guard lock(mutex_);
    const auto it = models_.find(key);
    if (it == models_.end()) { return std::nullopt; }
    return it->second;
}

std::map<std::string, std::string> Store::explicit_aliases() const {
    std::map<std::string, std::string> out;
    std::lock_guard lock(mutex_);
    for (const auto& [key, config] : models_) {
        if (config.alias && !config.alias->empty()) { out.emplace(lower(*config.alias), key.substr(0, key.find('@'))); }
    }
    return out;
}

void Store::put_model_config(const std::string& key, const StoredModelConfig& config) {
    std::unique_lock lock(mutex_);
    models_[key] = config;
    save(lock);
}

void Store::erase_model_config(const std::string& key) {
    std::unique_lock lock(mutex_);
    models_.erase(key);
    save(lock);
}

std::size_t Store::rewrite_model_args(const std::function<bool(Args&)>& change) {
    std::unique_lock lock(mutex_);
    std::size_t changed = 0;
    for (auto& [id, config] : models_) {
        if (config.args && change(*config.args)) { ++changed; }
    }
    if (changed != 0) { save(lock); }
    return changed;
}

std::vector<std::pair<std::string, StoredModelConfig>> Store::named_configs(const std::string& artifact_key) const {
    std::lock_guard lock(mutex_);
    std::vector<std::pair<std::string, StoredModelConfig>> out;
    for (const auto& [id, config] : models_) {
        if (is_named_config(id) && artifact_key_of(id) == artifact_key) { out.emplace_back(id, config); }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.second.updated_at.value_or(0) < b.second.updated_at.value_or(0);
    });
    return out;
}

std::vector<Store::ArtifactMove> Store::follow_artifacts(const std::vector<ArtifactSeen>& scanned) {
    std::unique_lock lock(mutex_);
    // The artifact keys the settings name.
    std::set<std::string> named;
    for (const auto& [id, config] : models_) { named.insert(artifact_key_of(id)); }
    const auto names = [&named](const std::optional<std::string>& id) {
        if (id && *id != "loaded") { named.insert(artifact_key_of(*id)); }
    };
    names(settings_.default_model);
    names(last_model_);
    for (const ModelRoute& route : settings_.model_routes) { names(route.target); }
    std::set<std::string> present;
    for (const ArtifactSeen& model : scanned) { present.insert(model.key); }

    std::vector<ArtifactMove> moved;
    for (const auto& [old_key, was] : artifacts_) {
        if (present.contains(old_key)) { continue; }
        const auto now = std::find_if(scanned.begin(), scanned.end(), [&](const ArtifactSeen& model) {
            return model.family == was.second && (!named.contains(old_key) || !named.contains(model.key)) &&
                   std::find(model.paths.begin(), model.paths.end(), was.first) != model.paths.end();
        });
        if (now != scanned.end()) { moved.push_back({old_key, now->key, named.contains(old_key)}); }
    }
    // Two configured models where one now is: merging their settings would drop one of each pair that collides, so
    // neither moves and each keeps its own. Said once a run; with one of the files gone, the other's settings move.
    std::map<std::string, int> claims;
    for (const ArtifactMove& move : moved) {
        if (move.settings) { ++claims[move.to]; }
    }
    std::vector<ArtifactMove> ambiguous;
    std::erase_if(moved, [&](const ArtifactMove& move) {
        if (!move.settings || claims.at(move.to) < 2) { return false; }
        if (ambiguous_.insert(move.from).second) { ambiguous.push_back({move.from, move.to, false, true}); }
        return true;
    });
    for (const auto& [old_key, new_key, settings, unused] : moved) {
        for (auto& [former, current] : former_) {
            if (current == old_key) { current = new_key; }
        }
        former_.insert_or_assign(old_key, new_key);
        if (!settings) { continue; }
        const auto renamed = [&](const std::string& id) {
            return artifact_key_of(id) == old_key ? new_key + id.substr(old_key.size()) : id;
        };
        std::map<std::string, StoredModelConfig> models;
        for (auto& [id, config] : models_) { models.emplace(renamed(id), std::move(config)); }
        models_ = std::move(models);
        if (settings_.default_model) { settings_.default_model = renamed(*settings_.default_model); }
        if (last_model_) { last_model_ = renamed(*last_model_); }
        for (ModelRoute& route : settings_.model_routes) { route.target = renamed(route.target); }
        named.erase(old_key);
        named.insert(new_key);
    }
    // Where everything found is, and where what is gone was last: a drive not there yet, or a file between its removal
    // and its replacement, is followed when it is back, also by a chat that nothing else names. What another model has
    // taken the place of is forgotten, unless the settings name it.
    std::set<std::string> taken;
    for (const ArtifactSeen& model : scanned) { taken.insert(model.paths.begin(), model.paths.end()); }
    std::map<std::string, std::pair<std::string, std::string>> artifacts = artifacts_;
    std::erase_if(artifacts, [&](const auto& entry) { return !named.contains(entry.first) && taken.contains(entry.second.first); });
    for (const ArtifactSeen& model : scanned) {
        if (!model.paths.empty()) { artifacts.insert_or_assign(model.key, std::pair(model.paths.front(), model.family)); }
    }
    // An id that is back is no former one.
    std::erase_if(former_, [&](const auto& ids) { return present.contains(ids.first); });
    if (!moved.empty() || artifacts != artifacts_) {
        artifacts_ = std::move(artifacts);
        save(lock);
    }
    moved.insert(moved.end(), ambiguous.begin(), ambiguous.end());
    return moved;
}

std::map<std::string, std::string> Store::former_ids() const {
    std::lock_guard lock(mutex_);
    return former_;
}

std::optional<std::string> Store::current_id(const std::string& config_id) const {
    std::lock_guard lock(mutex_);
    const std::string key = artifact_key_of(config_id);
    const auto now        = former_.find(key);
    if (now == former_.end()) { return std::nullopt; }
    return now->second + config_id.substr(key.size());
}

std::optional<std::string> Store::artifact_path(const std::string& artifact_key) const {
    std::lock_guard lock(mutex_);
    const auto seen = artifacts_.find(artifact_key);
    if (seen == artifacts_.end() || seen->second.first.empty()) { return std::nullopt; }
    return seen->second.first;
}

bool Store::forget_model(const std::string& artifact_key) {
    std::unique_lock lock(mutex_);
    const auto names = [&](const std::optional<std::string>& id) { return id && artifact_key_of(*id) == artifact_key; };
    const bool is_default = names(settings_.default_model), is_last = names(last_model_);
    if (is_default) { settings_.default_model.reset(); }
    if (is_last) { last_model_.reset(); }
    // Deleted, not merely away: a later model at its path is not its update. A route's target keeps its place, by which
    // the router knows it was deleted and skips it.
    const bool routed = std::any_of(settings_.model_routes.begin(), settings_.model_routes.end(),
                                    [&](const ModelRoute& route) { return names(route.target); });
    const bool dropped = !routed && artifacts_.erase(artifact_key) != 0;
    if (is_default || is_last || dropped) { save(lock); }
    return is_default || is_last;
}

bool Store::add_api_key(const ApiKey& key) {
    std::unique_lock lock(mutex_);
    // Checked and added under one hold of the lock: two requests for one name cannot both succeed.
    for (const ApiKey& existing : settings_.api_keys) {
        if (iequals(existing.name, key.name)) { return false; }
    }
    settings_.api_keys.push_back(key);
    save(lock);
    return true;
}

std::optional<Store::KeyRemoval> Store::remove_api_key(const std::string& id) {
    std::unique_lock lock(mutex_);
    const auto before = settings_.api_keys.size();
    std::erase_if(settings_.api_keys, [&](const ApiKey& key) { return key.id == id; });
    if (settings_.api_keys.size() == before) { return std::nullopt; }
    // One save for both: no request, and no start after a crash, finds the management open without a key.
    const KeyRemoval removed{.closed_remote_admin = settings_.api_keys.empty() && settings_.allow_remote_admin};
    if (removed.closed_remote_admin) { settings_.allow_remote_admin = false; }
    save(lock);
    return removed;
}

std::optional<ApiKey> Store::use_api_key(std::string_view secret) {
    if (secret.empty()) { return std::nullopt; }
    const std::string hash = sha256_hex(secret);
    std::lock_guard lock(mutex_);
    for (ApiKey& key : settings_.api_keys) {
        if (key.hash == hash) {
            key.last_used_at = now_ms();
            return key;
        }
    }
    return std::nullopt;
}

std::string artifact_key_of(std::string_view config_id) {
    return std::string(config_id.substr(0, config_id.find('@')));
}

bool is_named_config(std::string_view config_id) { return config_id.find('@') != std::string_view::npos; }

std::string new_config_id(const std::string& artifact_key) {
    std::random_device device;
    const std::uint32_t value = device();
    return artifact_key + "@" + hex_string(reinterpret_cast<const std::uint8_t*>(&value), sizeof(value));
}

std::optional<std::string> Store::last_model() const {
    std::lock_guard lock(mutex_);
    return last_model_;
}

void Store::set_last_model(const std::optional<std::string>& key) {
    std::unique_lock lock(mutex_);
    if (last_model_ == key) { return; }
    last_model_ = key;
    save(lock);
}

HfToken effective_hf_token(const std::string& saved) {
    if (!saved.empty()) { return {saved, "settings"}; }
    for (const char* name : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}) {
        if (const char* value = std::getenv(name); value != nullptr && *value != '\0') {
            const std::string token = trim(value);
            if (!token.empty()) { return {token, "environment"}; }
        }
    }
    std::filesystem::path file;
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home != nullptr && *hf_home != '\0') {
        file = std::filesystem::path(hf_home) / "token";
    } else {
        file = home_dir() / ".cache" / "huggingface" / "token";
    }
    if (const std::optional<std::string> token = read_file(file)) {
        std::string value = trim(*token);
        if (!value.empty()) { return {std::move(value), "login"}; }
    }
    return {};
}

std::string Store::hf_token() const {
    std::string saved;
    {
        std::lock_guard lock(mutex_);
        saved = settings_.hf_token;
    }
    return effective_hf_token(saved).token;
}

Json Store::downloads() const {
    std::lock_guard lock(mutex_);
    return downloads_;
}

void Store::set_downloads(const Json& jobs) {
    std::unique_lock lock(mutex_);
    if (downloads_ == jobs) { return; }
    downloads_ = jobs;
    save(lock);
}

Json Store::state_locked() const {
    Json models = Json::object();
    for (const auto& [key, config] : models_) {
        Json value = {{"listed", config.listed}};
        if (config.name) { value["name"] = *config.name; }
        if (config.alias) { value["alias"] = *config.alias; }
        if (config.alias && config.alias_settled) { value["alias_settled"] = true; }
        if (config.args) { value["args"] = *config.args; }
        if (!config.env.empty()) {
            Json env = Json::array();
            for (const auto& [name, setting] : config.env) { env.push_back({{"name", name}, {"value", setting}}); }
            value["env"] = env;
        }
        if (config.idle_unload_min) { value["idle_unload_min"] = *config.idle_unload_min; }
        if (config.updated_at) { value["updated_at"] = *config.updated_at; }
        models[key] = std::move(value);
    }
    Json artifacts = Json::object();
    for (const auto& [key, seen] : artifacts_) { artifacts[key] = {{"path", seen.first}, {"family", seen.second}}; }
    return {{"schema", kSchema},
            {"settings", settings_file_json(settings_)},
            {"models", models},
            {"artifacts", artifacts},
            {"former_ids", former_},
            {"last_model", last_model_ ? Json(*last_model_) : Json(nullptr)},
            {"downloads", downloads_}};
}

void Store::save(std::unique_lock<std::mutex>& lock) {
    if (!take_up_locked()) { // held: the change stays in memory until the file can be read
        lock.unlock();
        return;
    }
    const Json memory = state_locked();
    // The change stays in memory when it cannot be saved (and is saved again by the next change); the launcher's
    // event log reports the failure (take_save_failure).
    // Nothing is printed here: a console with selected text holds the write until a click, and every request waits for
    // the lock held around it.
    const auto failed = [this](const std::exception& error) { save_failure_ = error.what(); };
    std::string text;
    try {
        // A string that is not UTF-8 (an OS error message in the system code page) is written with U+FFFD
        // rather than failing every later save.
        text = memory.dump(2, ' ', false, Json::error_handler_t::replace) + "\n";
    } catch (const std::exception& error) {
        failed(error);
        lock.unlock();
        return;
    }
    const std::uint64_t generation = ++generation_;
    // The disk write (a flush and two renames: milliseconds, seconds while a scanner holds the file) runs with the
    // lock released, so the settings every request reads never wait for it. Writes go one at a time, and a snapshot
    // older than the one on disk is not written: the newest change is the one that stays.
    lock.unlock();
    std::lock_guard write(write_mutex_);
    if (generation <= written_generation_) { return; }
    try {
        write_file_atomic(memory_file(), text, true);
        written_generation_ = generation;
    } catch (const std::exception& error) {
        std::lock_guard relock(mutex_);
        failed(error);
    }
}

std::optional<std::string> Store::take_save_failure() {
    std::lock_guard lock(mutex_);
    return std::exchange(save_failure_, std::nullopt);
}

} // namespace infernix::launcher
