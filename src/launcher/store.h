#pragma once

// Everything the launcher remembers between runs, in one file beside the launcher,
// infernix-launcher.json: its settings, each artifact's model id, listing and launch parameters
// (keyed by artifact id, so moving or renaming the files keeps them), the last model loaded and the
// download queue. The file is replaced atomically on every change. One that cannot be read at the start is never
// written over: it is taken up once it can be read, with the changes made meanwhile.

#include "launcher/args.h"
#include "launcher/util.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace infernix::launcher {

// A named API key: the launcher keeps only the secret's SHA-256 and its first characters.
struct ApiKey {
    std::string id;     // 8 hex digits
    std::string name;
    std::string hash;   // SHA-256 of the secret, hex
    std::string prefix; // the secret's first 8 characters
    std::string scope = "api"; // api | admin
    std::int64_t created_at = 0;
    std::optional<std::int64_t> last_used_at;
};

// Requests naming a model that matches `pattern` (case-insensitive, `*` any run) go to `target`:
// a configuration id, or "loaded".
struct ModelRoute {
    std::string pattern;
    std::string target;
    bool operator==(const ModelRoute&) const = default;
};

struct Settings {
    std::string host                 = "127.0.0.1";
    int port                         = 1234;
    std::vector<ApiKey> api_keys;
    bool cors                        = true;
    bool allow_remote_admin          = false;
    std::string serve_executable;
    std::vector<std::string> model_dirs;
    int scan_depth                   = 2;
    std::string download_dir;
    int child_port                   = 0;
    int drain_timeout_s              = 120;
    int load_timeout_s               = 1200;
    int stop_timeout_s               = 180;
    int idle_unload_min              = 0;
    std::vector<ModelRoute> model_routes;
    bool pin_loaded                  = false;
    // Answer llama-server's router API (/props, /models/load, /models/unload, /models/sse) for
    // tools with a llama.cpp provider. Off: tools that tell servers apart by these paths (Hermes)
    // do not take the launcher for llama.cpp.
    bool llamacpp_api                = false;
    std::string unknown_model        = "loaded";
    std::optional<std::string> default_model;
    bool autoload                    = false;
    int download_connections         = 8;
    bool verify_downloads            = true;
    std::string hf_token;
    bool open_browser                = true;
    bool persist_prefix_cache        = false;
    bool keep_awake                  = true; // the PC, while a model works or a download runs
    std::string log_dir;             // "" = the launcher's data folder
    bool log_bodies                  = false;
    bool watchdog                    = true;
    bool restart_on_failure          = true;
    int hang_timeout_s               = 60;
    int stall_timeout_s              = 300;
    int load_ram_floor_mib           = 2048; // 0: off
};

// A configuration id: an artifact key (the artifact's default configuration) or
// "<artifact key>@<8 hex>" (a named configuration).
[[nodiscard]] std::string artifact_key_of(std::string_view config_id);
[[nodiscard]] bool is_named_config(std::string_view config_id);
[[nodiscard]] std::string new_config_id(const std::string& artifact_key);

using EnvVars = std::vector<std::pair<std::string, std::string>>;

// The persisted part of one configuration; absent members follow the computed defaults. A named
// configuration always has its name and its own args.
struct StoredModelConfig {
    std::optional<std::string> name;
    std::optional<std::string> alias;
    bool alias_settled = false; // the launcher gave it (the name's own id was another configuration's): it follows the next name
    bool listed = true;
    std::optional<Args> args;
    EnvVars env;
    std::optional<int> idle_unload_min; // none: the global setting; 0: never
    std::optional<std::int64_t> updated_at;
};

// A model as a scan found it: its artifact's key, where it is (the preferred path first) and its family.
struct ArtifactSeen {
    std::string key;
    std::vector<std::string> paths;
    std::string family;
};

class Store {
public:
    static constexpr const char* kMemoryFile = "infernix-launcher.json";

    explicit Store(std::filesystem::path data_dir);

    [[nodiscard]] const std::filesystem::path& data_dir() const noexcept { return data_dir_; }
    [[nodiscard]] std::filesystem::path memory_file() const;

    [[nodiscard]] Settings settings() const;
    // Applies a SettingsPatch-shaped JSON object; returns true when a restart-only member changed
    // (host, port, CORS or remote admin).
    bool patch_settings(const Json& patch);
    void update_settings(const std::function<void(Settings&)>& change);

    [[nodiscard]] std::optional<StoredModelConfig> model_config(const std::string& key) const;
    void put_model_config(const std::string& key, const StoredModelConfig& config);
    void erase_model_config(const std::string& key);
    // Applies `change` to every configuration's own args (true: it changed them), saving once; returns how many changed.
    std::size_t rewrite_model_args(const std::function<bool(Args&)>& change);
    // Every configuration's explicit model id, lowered, with the artifact key its configuration belongs to (the key
    // before a named configuration's '@'): default_alias's reserved ids.
    [[nodiscard]] std::map<std::string, std::string> explicit_aliases() const;
    // The named configurations of an artifact, oldest first.
    [[nodiscard]] std::vector<std::pair<std::string, StoredModelConfig>> named_configs(const std::string& artifact_key) const;

    // After a scan: an update or a new conversion gives the model at a path a new artifact id. When what the settings
    // name is in no folder any more and a model of its family, with no settings of its own, is where it was, the
    // configurations, the default and last model and the routes move to the new id. Returns every model that got a new
    // id at its path, also one that no setting names (`settings` false): what the launcher keeps for the old id, such as a
    // saved prefix cache, is of weights that are gone. Where two named models would move to one id, neither does: each is
    // returned once, `ambiguous`, with nothing changed for it.
    struct ArtifactMove {
        std::string from, to;
        bool settings  = false;
        bool ambiguous = false;
        bool operator==(const ArtifactMove&) const = default;
    };
    std::vector<ArtifactMove> follow_artifacts(const std::vector<ArtifactSeen>& scanned);
    // The artifact ids that models had before, each with the one it has now: what still names an old one, a chat or a client,
    // finds its model by them.
    [[nodiscard]] std::map<std::string, std::string> former_ids() const;
    // A configuration id with its artifact's present id in place of a former one; nullopt when its artifact has no newer id.
    [[nodiscard]] std::optional<std::string> current_id(const std::string& config_id) const;
    // Where the artifact was last seen; nullopt when no scan has.
    [[nodiscard]] std::optional<std::string> artifact_path(const std::string& artifact_key) const;
    // Its files were deleted: it is no longer the default or the last model, and no model that comes to its path follows
    // it. True when it was the default or the last model.
    bool forget_model(const std::string& artifact_key);

    // Named API keys (the secrets themselves are never stored).
    // False, with nothing added, when a key of that name (any case) exists.
    bool add_api_key(const ApiKey& key);
    // Nothing when no key has that id. Without any key, "Manage from other computers" lets every computer in, so the end of
    // the last key turns that setting off in the same save.
    struct KeyRemoval {
        bool closed_remote_admin = false;
    };
    std::optional<KeyRemoval> remove_api_key(const std::string& id);
    // The key whose secret this is; records its use (saved with the next change).
    [[nodiscard]] std::optional<ApiKey> use_api_key(std::string_view secret);

    [[nodiscard]] std::optional<std::string> last_model() const;
    void set_last_model(const std::optional<std::string>& key);

    // The download queue (owned by Downloads, kept here so one file holds everything).
    [[nodiscard]] Json downloads() const;
    void set_downloads(const Json& jobs);

    // The Hugging Face token: settings, else HF_TOKEN, else the huggingface_hub token file.
    [[nodiscard]] std::string hf_token() const;

    // Why the last save of the memory file failed, once (then empty until another fails): the change it held is
    // in memory only until a later save succeeds.
    [[nodiscard]] std::optional<std::string> take_save_failure();

    // Whether the memory file could not be read yet and nothing here has an API key: it may hold some.
    [[nodiscard]] bool keys_unknown() const;

    // After a start that could not read the memory file: takes it up if it can be read by now, keeping the changes
    // made since, and saves. True once, when it has been: the settings may then be others than the start saw.
    [[nodiscard]] bool take_up();

private:
    void load();
    // The state as the memory file holds it, and the state from such an object (mutex_ held).
    [[nodiscard]] Json state_locked() const;
    void apply_locked(const Json& memory);
    // Reads a held memory file if it can be read by now; false while it cannot (mutex_ held).
    bool take_up_locked();
    // Called with `lock` (on mutex_) held after a change: snapshots the state, then writes it with the lock released
    // (it returns released), so a slow disk never holds up the readers.
    void save(std::unique_lock<std::mutex>& lock);

    std::filesystem::path data_dir_;
    mutable std::mutex mutex_;
    Settings settings_;
    std::map<std::string, StoredModelConfig> models_;
    std::optional<std::string> last_model_;
    std::map<std::string, std::pair<std::string, std::string>> artifacts_; // key -> where it was last seen, family
    std::map<std::string, std::string> former_; // former_ids()
    std::set<std::string> ambiguous_;           // follow_artifacts: the conflicts already returned
    Json downloads_ = Json::array();
    bool held_     = false; // the memory file could not be read: nothing is written over it
    Json held_base_;        // the state as it was started with: what differs from it is a change to keep
    bool taken_up_ = false; // read since, and take_up() has not said so yet
    std::chrono::steady_clock::time_point next_read_;
    mutable std::optional<std::string> save_failure_;
    mutable std::uint64_t generation_ = 0;         // snapshots taken (mutex_)
    mutable std::mutex write_mutex_;               // one write of the memory file at a time
    mutable std::uint64_t written_generation_ = 0; // the newest snapshot on disk (write_mutex_)
};

[[nodiscard]] Json settings_to_json(const Settings& settings);

// Whether a settings change can change how a model loads or whether it can (the server program and its port, the
// model folders, the load limits): only then may a load that failed be tried again at once. A preference such as the
// theme, a key name or a log folder leaves a failed model held off.
[[nodiscard]] bool load_settings_changed(const Settings& before, const Settings& after);

// The Hugging Face token downloads use and where it came from: the saved setting ("settings"), then
// HF_TOKEN / HUGGING_FACE_HUB_TOKEN ("environment"), then the login file under HF_HOME or
// ~/.cache/huggingface ("login"); both empty when there is none.
struct HfToken {
    std::string token;
    std::string source;
};
[[nodiscard]] HfToken effective_hf_token(const std::string& saved);

// The folder for infernix-launcher.json (and, unless Settings::log_dir names another, the logs): the
// launcher's own folder, so the
// launcher is portable; when that folder cannot be written (Program Files, a read-only share), the
// user's %LOCALAPPDATA%\Infernix\launcher (Linux $XDG_CONFIG_HOME/infernix/launcher or
// ~/.config/infernix/launcher) with `fallback` set.
struct DataDirChoice {
    std::filesystem::path dir;
    bool fallback = false;
};
[[nodiscard]] DataDirChoice choose_data_dir();
[[nodiscard]] std::filesystem::path user_data_dir();

} // namespace infernix::launcher
