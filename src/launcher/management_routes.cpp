// The launcher's management API (/launcher/api; Launcher members, launcher.h): its routes by area,
// registered in the order register_management_routes calls them (httplib answers a request with the first
// route that matches it), each behind admin_allowed unless it says otherwise.

#include "launcher/launcher.h"

#include "launcher/http_access.h"
#include "launcher/launch_script.h"
#include "launcher/process.h"
#include "launcher/route_support.h"
#include "launcher/sha256.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <regex>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace infernix::launcher {
namespace {

// A query parameter's unsigned value, `fallback` without it; std::invalid_argument (a 400) when it
// is not one in range.
std::uint64_t query_u64(const Request& request, const char* name, std::uint64_t fallback) {
    if (!request.has_param(name)) { return fallback; }
    const std::string text = request.get_param_value(name);
    std::uint64_t value    = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(std::string(name) + " is not an unsigned integer in range");
    }
    return value;
}

// Folder listing for the folder and file picker. With `files`, the folder's files follow its folders, and a path
// that is no folder but sits in one (a file, or a file not written yet) lists that folder with its name as
// `selected`.
Json list_folder(const std::string& path_text, const bool files) {
    Json entries = Json::array();
    Json out     = {{"path", path_text}, {"parent", nullptr}, {"free_bytes", nullptr}, {"total_bytes", nullptr},
                    {"selected", nullptr}, {"error", nullptr}};
    if (path_text.empty()) {
#ifdef _WIN32
        const DWORD drives = GetLogicalDrives();
        for (int i = 0; i < 26; ++i) {
            if ((drives & (1u << i)) == 0) { continue; }
            const std::string root = std::string(1, static_cast<char>('A' + i)) + ":\\";
            const UINT type        = GetDriveTypeA(root.c_str());
            if (type == DRIVE_NO_ROOT_DIR || type == DRIVE_CDROM) { continue; }
            entries.push_back({{"name", root}, {"path", root}, {"kind", "drive"}});
        }
#else
        entries.push_back({{"name", "/"}, {"path", "/"}, {"kind", "drive"}});
        if (const char* home = std::getenv("HOME")) {
            entries.push_back({{"name", std::string("~ (") + home + ")"}, {"path", home}, {"kind", "dir"}});
        }
#endif
        out["entries"] = entries;
        return out;
    }
    std::filesystem::path path = utf8_path(path_text);
    std::error_code error;
    if (files) {
        std::error_code status_error;
        const std::filesystem::path folder = path.parent_path();
        if (!std::filesystem::is_directory(path, status_error) && path.has_filename() && !folder.empty() &&
            folder != path && std::filesystem::is_directory(folder, status_error)) {
            out["selected"] = path_utf8(path.filename());
            path            = folder;
            out["path"]     = path_utf8(path);
        }
    }
    struct Found {
        std::string name;
        std::filesystem::path path;
        std::uint64_t size = 0;
    };
    std::vector<Found> dirs;
    std::vector<Found> found_files;
    // Opened without skip_permission_denied, so a folder the service cannot open reports its error instead of an empty
    // listing; stepped with an error code, so a folder that goes away mid-listing keeps the entries read so far.
    std::filesystem::directory_iterator listing(path, error);
    for (; !error && listing != std::filesystem::directory_iterator(); listing.increment(error)) {
        const std::filesystem::directory_entry& entry = *listing;
        std::error_code status_error;
        const bool is_dir = entry.is_directory(status_error);
        if (!is_dir && !(files && entry.is_regular_file(status_error))) { continue; }
        const std::string name = path_utf8(entry.path().filename());
        if (name.empty() || name.front() == '.' || name == "$RECYCLE.BIN" || name == "System Volume Information") {
            continue;
        }
        if (is_dir) {
            dirs.push_back({name, entry.path()});
        } else {
            const std::uintmax_t size = entry.file_size(status_error);
            found_files.push_back({name, entry.path(), status_error ? 0 : static_cast<std::uint64_t>(size)});
        }
    }
    if (error) { out["error"] = error_text(error); }
    const auto by_name = [](const Found& a, const Found& b) { return lower(a.name) < lower(b.name); };
    std::sort(dirs.begin(), dirs.end(), by_name);
    std::sort(found_files.begin(), found_files.end(), by_name);
    for (const Found& dir : dirs) { entries.push_back({{"name", dir.name}, {"path", path_utf8(dir.path)}, {"kind", "dir"}}); }
    for (const Found& file : found_files) {
        entries.push_back({{"name", file.name}, {"path", path_utf8(file.path)}, {"kind", "file"}, {"size_bytes", file.size}});
    }
#ifdef _WIN32
    // A typed path may spell the file in another case than the folder holds it; the entry's own spelling is what the
    // picker compares the selection with.
    if (out["selected"].is_string()) { // null (no file named) unless the path named a file
        const std::string typed = out["selected"].get<std::string>();
        const bool exact = std::any_of(found_files.begin(), found_files.end(), [&](const Found& f) { return f.name == typed; });
        if (!exact) {
            for (const Found& file : found_files) {
                if (iequals(file.name, typed)) { out["selected"] = file.name; break; }
            }
        }
    }
#endif
    out["entries"] = entries;
    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty() && parent != path) {
        out["parent"] = path_utf8(parent);
    } else {
        out["parent"] = "";
    }
    const std::filesystem::space_info space = std::filesystem::space(path, error);
    if (!error) {
        out["free_bytes"]  = space.available;
        out["total_bytes"] = space.capacity;
    }
    return out;
}

// A management request's body: a JSON object, {} when empty; std::invalid_argument (a 400) for anything else.
Json body_json(const Request& request) {
    if (request.body.empty()) { return Json::object(); }
    Json value = parse_client_json(request.body);
    if (!value.is_object()) { throw std::invalid_argument("the request body must be a JSON object"); }
    return value;
}

} // namespace

httplib::Server::Handler Launcher::admin(httplib::Server::Handler handler) {
    return [this, handler = std::move(handler)](const Request& request, Response& response) {
        if (!admin_allowed(request, response)) { return; }
        try {
            handler(request, response);
        } catch (const std::invalid_argument& error) {
            send_error(response, 400, "invalid_request", error.what());
        } catch (const Json::exception& error) {
            send_error(response, 400, "invalid_json", error.what());
        } catch (const std::exception& error) { send_error(response, 502, "failed", error.what()); }
    };
}

void Launcher::register_management_routes() {
    const std::string api = "/launcher/api";
    register_settings_routes(api);
    register_config_routes(api);
    register_status_routes(api);
    register_download_routes(api);
    register_update_routes(api);
    register_disk_routes(api);
    register_key_routes(api);
    register_chat_routes(api);
    register_usage_routes(api);
    register_fs_routes(api);
    register_event_routes(api);
}

void Launcher::register_settings_routes(const std::string& api) {
    server_.Get(api + "/state", admin([this](const Request&, Response& s) { send_json(s, state_json()); }));
    server_.Get(api + "/settings",
                admin([this](const Request&, Response& s) { send_json(s, settings_to_json(store_.settings())); }));
    server_.Put(api + "/settings", admin([this](const Request& q, Response& s) {
                    const Json patch           = body_json(q);
                    const Settings before      = store_.settings();
                    // A folder before it is stored: "Open the log folder" hands it to the system, which would run a
                    // program that stood there.
                    if (patch.is_object() && patch.contains("log_dir") && patch["log_dir"].is_string()) {
                        const std::string dir = trim(patch["log_dir"].get<std::string>());
                        if (!dir.empty() && dir != before.log_dir) {
                            std::error_code error;
                            std::filesystem::create_directories(utf8_path(dir), error);
                            if (!std::filesystem::is_directory(utf8_path(dir), error)) {
                                throw std::invalid_argument("the log folder is not a folder that can be made: " + dir);
                            }
                        }
                    }
                    (void)store_.patch_settings(patch);
                    const Settings after = store_.settings();
                    // A load that failed may succeed now (the server port, say): only when a setting that decides
                    // how or whether a model loads changed, not for a cosmetic save.
                    if (load_settings_changed(before, after)) { router_->clear_holds(); }
                    // Turned off, remote management is closed for the rest of this run: turning it on again waits for
                    // a restart, as it does in a run that started with it off.
                    if (!after.allow_remote_admin) { applied_remote_admin_ = false; }
                    // Against what this process listens with, not the previous save: putting the old values back
                    // ends the warning.
                    restart_required_ = restart_needed(after);
                    // A different infernix-serve takes other options: the scan loop reads its option table again.
                    if (before.model_dirs != after.model_dirs || before.scan_depth != after.scan_depth ||
                        before.serve_executable != after.serve_executable) {
                        request_scan();
                    }
                    // The event log names what changed (secrets only as set or cleared).
                    const Json old_values = settings_to_json(before), new_values = settings_to_json(after);
                    std::string changed;
                    for (const auto& [name, value] : new_values.items()) {
                        if (old_values.value(name, Json()) == value) { continue; }
                        changed += (changed.empty() ? "" : ", ") + name;
                        if (name != "hf_token_set") { changed += " = " + value.dump(); }
                    }
                    if (!changed.empty()) { event("info", "settings", "settings changed: " + changed); }
                    apply_log_dir();
                    const Json settings = settings_to_json(after);
                    publish("settings", settings);
                    send_json(s, settings);
                }));
    server_.Get(api + "/library", admin([this](const Request&, Response& s) { send_json(s, library_json()); }));
    server_.Post(api + "/library/rescan", admin([this](const Request&, Response& s) {
                     request_scan();
                     send_json(s, {{"ok", true}});
                 }));
    server_.Post(api + "/dirs", admin([this](const Request& q, Response& s) {
                     const std::string path = trim(json_or<std::string>(body_json(q), "path", ""));
                     std::error_code error;
                     if (path.empty() || !std::filesystem::is_directory(utf8_path(path), error)) {
                         throw std::invalid_argument("not a folder: " + path);
                     }
                     store_.update_settings([&](Settings& settings) {
                         if (std::find(settings.model_dirs.begin(), settings.model_dirs.end(), path) ==
                             settings.model_dirs.end()) {
                             settings.model_dirs.push_back(path);
                         }
                     });
                     event("info", "settings", "model folder added: " + path);
                     request_scan();
                     const Json settings = settings_to_json(store_.settings());
                     publish("settings", settings);
                     send_json(s, settings);
                 }));
    server_.Delete(api + "/dirs", admin([this](const Request& q, Response& s) {
                       const std::string path = q.get_param_value("path");
                       store_.update_settings([&](Settings& settings) {
                           settings.model_dirs.erase(
                               std::remove(settings.model_dirs.begin(), settings.model_dirs.end(), path),
                               settings.model_dirs.end());
                       });
                       event("info", "settings", "model folder removed: " + path);
                       request_scan();
                       const Json settings = settings_to_json(store_.settings());
                       publish("settings", settings);
                       send_json(s, settings);
                   }));
}

void Launcher::register_config_routes(const std::string& api) {
    // Model configurations: {id} is a configuration id (an artifact key, or "<key>@<8 hex>").
    const std::string config_path = R"(/models/([0-9a-f]{32}(?:@[0-9a-f]{8})?))";
    const auto with_config = [this](const Request& q, const std::function<void(const ConfigRef&, const LibraryScan&)>& f) {
        std::lock_guard lock(library_mutex_);
        const std::optional<ConfigRef> ref = find_config_locked(q.matches[1].str());
        if (!ref) { throw std::invalid_argument("no configuration " + q.matches[1].str()); }
        f(*ref, library_);
    };
    const auto parse_args = [this](const Json& value) {
        if (!value.is_array()) { throw std::invalid_argument("args must be an array"); }
        Args args;
        for (const Json& arg : value) {
            if (!arg.is_string()) { throw std::invalid_argument("args must be strings"); }
            args.push_back(arg.get<std::string>());
        }
        const ServeOptions serve = serve_options();
        const TakesValue takes   = [&serve](std::string_view f) { return serve.takes_value(f); };
        split_equals_forms(args, takes);
        strip_managed_flags(args, takes);
        return args;
    };
    // Options to set on a configuration's own parameters (LoadSuggestion::changes).
    const auto parse_changes = [](const Json& value) {
        if (!value.is_array()) { throw std::invalid_argument("changes must be an array of {flag, value}"); }
        std::vector<FlagChange> changes;
        for (const Json& change : value) {
            const std::string flag = json_or<std::string>(change, "flag", "");
            if (!flag.starts_with("--") || flag.size() == 2 || flag.find_first_of("= \t\r\n") != std::string::npos ||
                !change.contains("value") || !change["value"].is_string()) {
                throw std::invalid_argument("changes must be an array of {flag, value}");
            }
            changes.push_back({flag, change["value"].get<std::string>()});
        }
        return changes;
    };
    const auto parse_env = [](const Json& value) {
        if (!value.is_array()) { throw std::invalid_argument("env must be an array of {name, value}"); }
        EnvVars env;
        for (const Json& variable : value) {
            const std::string name = trim(json_or<std::string>(variable, "name", ""));
            if (name.empty() || name.find('=') != std::string::npos || name.find_first_of(" \t\r\n") != std::string::npos) {
                throw std::invalid_argument("not an environment variable name: \"" + name + "\"");
            }
            std::string setting = json_or<std::string>(variable, "value", "");
            if (setting.find_first_of("\r\n") != std::string::npos) {
                throw std::invalid_argument("the value of " + name + " holds a line break");
            }
            env.emplace_back(name, std::move(setting));
        }
        return env;
    };
    // A model id no other configuration uses (the library lock held).
    const auto check_alias = [this](const std::string& alias, const std::string& self, const LibraryScan& scan) {
        if (alias.find_first_of(" \t\r\n") != std::string::npos) {
            throw std::invalid_argument("the model id cannot contain spaces");
        }
        // The launcher adds this suffix to the ids it lists for Claude Code: an id that already ends in it could meet
        // another model's generated one.
        if (strip_claude_code(alias)) {
            throw std::invalid_argument("a model id cannot end in " + std::string(kClaudeCodeSuffix));
        }
        for (const ScannedModel& other : scan.models) {
            for (const std::string& id : config_ids(other)) {
                // A configuration's own id also names it in requests, so another configuration's id is taken too.
                if (id != self && (iequals(effective_alias(id, other, scan), alias) || iequals(id, alias))) {
                    throw std::invalid_argument("another configuration already uses the model id " + alias);
                }
            }
        }
    };
    const auto config_changed = [this](const Json& config, const std::string& what) {
        event("info", "settings", "configuration " + config.value("alias", "") + " " + what,
              {{"model_key", config.value("id", "")}, {"args", config.value("args", Json::array())}});
        publish("config", config);
        publish_library();
        publish_model_event("*", "models_reload"); // a model id or the listing may have changed
    };
    // A named configuration's model id follows its name; where that id is another configuration's, it gets one of its own.
    const auto settle_alias = [this](const std::string& id, StoredModelConfig& stored, const ScannedModel& model,
                                     const LibraryScan& scan) {
        const std::string alias = config_default_alias(id, model, scan);
        for (const ScannedModel& other : scan.models) {
            for (const std::string& other_id : config_ids(other)) {
                if (other_id == id || !iequals(effective_alias(other_id, other, scan), alias)) { continue; }
                stored.alias         = alias + "-" + id.substr(id.find('@') + 1, 4);
                stored.alias_settled = true;
                store_.put_model_config(id, stored);
                return;
            }
        }
    };
    server_.Get(api + config_path + "/config", admin([this, with_config](const Request& q, Response& s) {
                    with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                        send_json(s, model_config_json(ref.id, *ref.model, scan));
                    });
                }));
    server_.Put(api + config_path + "/config",
                admin([this, with_config, parse_args, parse_changes, parse_env, check_alias, settle_alias,
                       config_changed](const Request& q, Response& s) {
                    const Json patch = body_json(q);
                    std::optional<Args> patch_args =
                        patch.contains("args") ? std::optional<Args>(parse_args(patch["args"])) : std::nullopt;
                    const std::vector<FlagChange> changes =
                        patch.contains("changes") ? parse_changes(patch["changes"]) : std::vector<FlagChange>{};
                    const ServeOptions serve = changes.empty() ? ServeOptions{} : serve_options(); // may run --help
                    Json config;
                    with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                        const ScannedModel& m    = *ref.model;
                        const bool named         = is_named_config(ref.id);
                        StoredModelConfig stored = store_.model_config(ref.id).value_or(StoredModelConfig{});
                        const std::optional<std::string> settled = stored.alias_settled ? stored.alias : std::nullopt;
                        if (patch.contains("name") && named) {
                            const std::string name = trim(json_or<std::string>(patch, "name", ""));
                            if (name.empty()) { throw std::invalid_argument("a configuration needs a name"); }
                            if (settled && name != stored.name) {
                                stored.alias.reset();
                                stored.alias_settled = false;
                            }
                            stored.name = name;
                        }
                        if (patch.contains("alias")) {
                            const std::string alias     = trim(json_or<std::string>(patch, "alias", ""));
                            const std::string def_alias = config_default_alias(ref.id, m, scan);
                            if (settled && alias == *settled) {
                                // As the launcher gave it: the page sends it back with every change.
                            } else if (alias.empty() || alias == def_alias) {
                                // Back to the derived id: another configuration may have taken it meanwhile.
                                if (stored.alias) { check_alias(def_alias, ref.id, scan); }
                                stored.alias.reset();
                            } else {
                                check_alias(alias, ref.id, scan);
                                stored.alias         = alias;
                                stored.alias_settled = false;
                            }
                        }
                        if (patch.contains("listed")) { stored.listed = json_or<bool>(patch, "listed", true); }
                        if (!changes.empty()) {
                            // On the parameters as they are now, not as whoever asks last saw them.
                            if (!patch_args) { patch_args = effective_args(ref.id, m, scan); }
                            for (const FlagChange& change : changes) { set_flag(*patch_args, change.flag, change.value); }
                            strip_managed_flags(*patch_args, [&serve](std::string_view f) { return serve.takes_value(f); });
                        }
                        if (patch_args) {
                            // The default configuration follows the defaults until it differs; a named
                            // one keeps its own.
                            if (!named && *patch_args == model_default_args(m, scan)) {
                                stored.args.reset();
                            } else {
                                stored.args = *patch_args;
                            }
                        }
                        if (patch.contains("env")) { stored.env = parse_env(patch["env"]); }
                        if (patch.contains("idle_unload_min")) {
                            const Json& value = patch["idle_unload_min"];
                            if (value.is_null()) {
                                stored.idle_unload_min.reset();
                            } else if (value.is_number_integer() && value.get<std::int64_t>() >= 0 &&
                                       value.get<std::int64_t>() <= 100000) {
                                stored.idle_unload_min = value.get<int>();
                            } else {
                                throw std::invalid_argument("idle_unload_min is minutes (0: never, at most 100000) or null");
                            }
                        }
                        stored.updated_at = now_ms();
                        store_.put_model_config(ref.id, stored);
                        if (named && patch.contains("name") && !stored.alias) { settle_alias(ref.id, stored, m, scan); }
                        router_->clear_hold(ref.id); // a changed configuration may load now
                        config = model_config_json(ref.id, m, scan);
                    });
                    config_changed(config, "saved");
                    send_json(s, config);
                }));
    server_.Post(api + R"(/models/([0-9a-f]{32})/configs)",
                 admin([this, with_config, parse_args, parse_env, check_alias, settle_alias,
                        config_changed](const Request& q, Response& s) {
                     const Json body        = body_json(q);
                     const std::string name = trim(json_or<std::string>(body, "name", ""));
                     if (name.empty()) { throw std::invalid_argument("a configuration needs a name"); }
                     const std::optional<Args> body_args =
                         body.contains("args") ? std::optional<Args>(parse_args(body["args"])) : std::nullopt;
                     Json config;
                     with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                         StoredModelConfig stored;
                         stored.name = name;
                         if (body.contains("from")) {
                             // A copy of one of this artifact's configurations, its Default (id: the artifact key)
                             // among them. A source that is gone (deleted in another tab) is refused, not replaced by
                             // the defaults without a word.
                             const std::string from = json_or<std::string>(body, "from", "");
                             if (artifact_key_of(from) != ref.model->key || !find_config_locked(from)) {
                                 throw std::invalid_argument("the configuration to copy no longer exists: " + from);
                             }
                             stored.args = effective_args(from, *ref.model, scan);
                             stored.env  = effective_env(from);
                             if (const std::optional<StoredModelConfig> source = store_.model_config(from)) {
                                 stored.idle_unload_min = source->idle_unload_min;
                             }
                         } else {
                             // The artifact's computed defaults, whatever its Default configuration was edited to.
                             stored.args = model_default_args(*ref.model, scan);
                         }
                         if (body_args) { stored.args = *body_args; }
                         if (body.contains("env")) { stored.env = parse_env(body["env"]); }
                         const std::string id = new_config_id(ref.model->key);
                         if (const std::string alias = trim(json_or<std::string>(body, "alias", "")); !alias.empty()) {
                             check_alias(alias, id, scan);
                             stored.alias = alias;
                         }
                         stored.updated_at = now_ms();
                         store_.put_model_config(id, stored);
                         if (!stored.alias) { settle_alias(id, stored, *ref.model, scan); }
                         config = model_config_json(id, *ref.model, scan);
                     });
                     config_changed(config, "created");
                     send_json(s, config);
                 }));
    server_.Delete(api + config_path + "/config", admin([this, with_config](const Request& q, Response& s) {
                       std::string id, alias;
                       with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                           if (!is_named_config(ref.id)) {
                               throw std::invalid_argument("the default configuration cannot be deleted (restore it instead)");
                           }
                           id    = ref.id;
                           alias = effective_alias(ref.id, *ref.model, scan);
                       });
                       if (const InstanceSnapshot instance = supervisor_->snapshot();
                           instance.model_key == id && instance.state != InstanceState::Idle &&
                           instance.state != InstanceState::Failed) {
                           throw std::invalid_argument(alias + " is loaded: unload it first");
                       }
                       store_.erase_model_config(id);
                       (void)remove_prefix_cache(id);
                       event("info", "settings", "configuration " + alias + " deleted");
                       publish_library();
                       publish_model_event("*", "models_reload");
                       send_json(s, {{"ok", true}});
                   }));
    server_.Post(api + config_path + "/config/reset",
                 admin([this, with_config, config_changed, check_alias](const Request& q, Response& s) {
                     Json config;
                     with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                         const std::optional<StoredModelConfig> stored = store_.model_config(ref.id);
                         // The default configuration returns to its derived model id, which another configuration
                         // may use now that a custom id freed it.
                         if (!is_named_config(ref.id) && stored && stored->alias) {
                             check_alias(config_default_alias(ref.id, *ref.model, scan), ref.id, scan);
                         }
                         StoredModelConfig reset; // listed, as every configuration is by default
                         reset.updated_at = now_ms();
                         if (is_named_config(ref.id)) {
                             // A named configuration keeps its name and model id, with the defaults.
                             reset.name  = stored ? stored->name : std::nullopt;
                             reset.alias = stored ? stored->alias : std::nullopt;
                             reset.alias_settled = stored && stored->alias_settled;
                             reset.args  = model_default_args(*ref.model, scan);
                         }
                         store_.put_model_config(ref.id, reset);
                         router_->clear_hold(ref.id);
                         config = model_config_json(ref.id, *ref.model, scan);
                     });
                     config_changed(config, "restored to defaults");
                     send_json(s, config);
                 }));
    server_.Post(api + config_path + "/preview", admin([this, with_config, parse_args, parse_env](const Request& q, Response& s) {
                     const Json body = body_json(q);
                     std::string id, alias;
                     ScannedModel model;
                     Args args;
                     EnvVars env;
                     with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                         id    = ref.id;
                         model = *ref.model;
                         alias = effective_alias(ref.id, *ref.model, scan);
                         args  = effective_args(ref.id, *ref.model, scan);
                         // The check Save and the plan make: a value Save would refuse is refused here, not dropped from
                         // the command shown.
                         // The shape check Save makes, without its stripping: preview_json warns about the managed flags it
                         // finds ("set by the launcher, so removed").
                         if (body.contains("args")) {
                             if (!body["args"].is_array()) { throw std::invalid_argument("args must be an array"); }
                             args.clear();
                             for (const Json& arg : body["args"]) {
                                 if (!arg.is_string()) { throw std::invalid_argument("args must be strings"); }
                                 args.push_back(arg.get<std::string>());
                             }
                         }
                         env = body.contains("env") ? parse_env(body["env"]) : effective_env(ref.id);
                     });
                     // Outside the library lock: it runs --help when not cached and looks for the files named.
                     send_json(s, preview_json(id, model, alias, std::move(args), env));
                 }));
    server_.Get(api + config_path + "/script", admin([this, with_config](const Request& q, Response& s) {
                    const ScriptShell shell = q.get_param_value("shell") == "sh" ? ScriptShell::Sh : ScriptShell::Cmd;
                    with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                        const std::string alias = effective_alias(ref.id, *ref.model, scan);
                        const Args args         = completed_args(ref.id, effective_args(ref.id, *ref.model, scan));
                        const std::string text  = write_launch_script(shell, path_utf8(serve_executable()),
                                                                      path_utf8(ref.model->path), args,
                                                                      effective_env(ref.id), alias,
                                                                      path_utf8(options_.data_dir));
                        std::string file = "Launch-" + alias;
                        std::replace_if(file.begin(), file.end(), [](char c) { return std::string_view("\\/:*?\"<>|").find(c) != std::string_view::npos; }, '_');
                        send_json(s, {{"file_name", file + (shell == ScriptShell::Sh ? ".sh" : ".bat")}, {"text", text}});
                    });
                }));
    server_.Post(api + "/scripts/import", admin([this](const Request& q, Response& s) {
                     const Json body = body_json(q);
                     send_json(s, import_script_json(json_or<std::string>(body, "text", ""),
                                                     json_or<std::string>(body, "file_name", "")));
                 }));
    server_.Post(api + config_path + "/plan", admin([this, with_config, parse_args, parse_env](const Request& q, Response& s) {
                     // A plan reads the card's free memory, which the run's engine holds meanwhile.
                     const Json body = body_json(q);
                     const std::optional<Args> body_args =
                         body.contains("args") ? std::optional<Args>(parse_args(body["args"])) : std::nullopt;
                     std::string id;
                     ScannedModel model;
                     Args args;
                     EnvVars env;
                     with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                         id    = ref.id;
                         model = *ref.model;
                         args  = body_args ? *body_args : effective_args(ref.id, *ref.model, scan);
                         env   = body.contains("env") ? parse_env(body["env"]) : effective_env(ref.id);
                     });
                     send_json(s, fit_plan_json(id, model, args, env));
                 }));
    server_.Post(api + config_path + "/load", admin([this, with_config](const Request& q, Response& s) {
                     const bool force = json_or<bool>(body_json(q), "force", false);
                     std::string key, alias;
                     with_config(q, [&](const ConfigRef& ref, const LibraryScan& scan) {
                         key   = ref.id;
                         alias = effective_alias(ref.id, *ref.model, scan);
                     });
                     if (const std::optional<std::string> conflict = attached_conflict(key)) {
                         throw std::invalid_argument(*conflict);
                     }
                     event("info", "model", "load of " + alias + " requested from the launcher" + (force ? " (now)" : ""));
                     router_->request_load(key, force);
                     send_json(s, instance_json());
                 }));
    server_.Post(api + "/unload", admin([this](const Request&, Response& s) {
                     event("info", "model", "unload requested from the launcher");
                     router_->request_unload();
                     send_json(s, instance_json());
                 }));
    // Read-only unless control was explicitly requested.
    server_.Post(api + "/attach", admin([this](const Request& q, Response& s) {
                     const Json body = body_json(q);
                     const Json port = body.value("port", Json(nullptr));
                     if (!port.is_number_integer() || port < 1 || port > 65535) {
                         throw std::invalid_argument("give the port of the infernix-serve to attach to");
                     }
                     const std::string log_file = trim(json_or<std::string>(body, "log_file", ""));
                     if (body.contains("take_control") && !body.at("take_control").is_boolean()) {
                         throw std::invalid_argument("take_control must be true or false");
                     }
                     (void)attach_server(port.get<int>(), utf8_path(log_file), body.value("take_control", false));
                     send_json(s, instance_json());
                 }));
    server_.Post(api + "/restart", admin([this](const Request& q, Response& s) {
                     const InstanceSnapshot instance = supervisor_->snapshot();
                     // After an Unload the snapshot still names the model.
                     if (instance.model_key.empty() || instance.state == InstanceState::Idle) {
                         throw std::invalid_argument("no model is loaded");
                     }
                     // A page that asks for the restart of one model (the one it saved a setting of) must not restart
                     // another that was loaded meanwhile.
                     if (const std::string model = json_or<std::string>(body_json(q), "model", "");
                         !model.empty() && model != instance.model_key) {
                         throw std::invalid_argument("that model is not the one loaded now (" + instance.alias + ")");
                     }
                     if (instance.attached && !instance.controlled) {
                         throw std::invalid_argument("the launcher does not restart a server it did not start (attached)");
                     }
                     event("info", "model", "restart of " + instance.alias + " requested from the launcher");
                     router_->request_restart(instance.model_key);
                     send_json(s, instance_json());
                 }));
}

void Launcher::register_status_routes(const std::string& api) {
    // Live state.
    server_.Get(api + "/instance", admin([this](const Request&, Response& s) { send_json(s, instance_json()); }));
    server_.Get(api + "/logs", admin([this](const Request& q, Response& s) {
                    const std::uint64_t after = query_u64(q, "after", 0);
                    const auto limit = static_cast<std::size_t>(std::clamp<std::uint64_t>(query_u64(q, "limit", 2000), 1, 20000));
                    send_json(s, logs_.page(after, limit));
                }));
    server_.Get(api + "/eventlog", admin([this](const Request& q, Response& s) {
                    const std::uint64_t after = query_u64(q, "after", 0);
                    const auto limit = static_cast<std::size_t>(std::clamp<std::uint64_t>(query_u64(q, "limit", 2000), 1, 5000));
                    send_json(s, event_log_.page(after, limit));
                }));
    server_.Post(api + "/logs/open", admin([this](const Request&, Response& s) {
                     // Only the log folder: this opens a file manager on this computer. With a trailing separator the
                     // system opens the folder, not a program of the same name beside it.
                     const std::filesystem::path dir = event_log_.dir();
                     std::error_code error;
                     if (!std::filesystem::is_directory(dir, error) || !open_in_browser(path_utf8(dir / ""))) {
                         // The folder is named so the user can open it by hand.
                         throw std::runtime_error("this computer would not open the log folder " + path_utf8(dir));
                     }
                     send_json(s, {{"ok", true}});
                 }));
    server_.Get(api + "/metrics", admin([this](const Request&, Response& s) { send_json(s, supervisor_->metrics()); }));
    server_.Get(api + "/telemetry", admin([this](const Request&, Response& s) { send_json(s, telemetry_->history()); }));
    server_.Get(api + "/activity", admin([this](const Request&, Response& s) { send_json(s, activity_json()); }));
    server_.Get(api + "/serve/options", admin([this](const Request&, Response& s) {
                    send_json(s, to_json(serve_options(), supervisor_->serve_build()));
                }));
}

void Launcher::register_download_routes(const std::string& api) {
    // Catalog and downloads.
    server_.Get(api + "/catalog", admin([this](const Request&, Response& s) { send_json(s, catalog_); }));
    server_.Get(api + "/hf/files", admin([this](const Request& q, Response& s) {
                    send_json(s, hf_files_json(trim(q.get_param_value("repo"))));
                }));
    server_.Get(api + "/hf/adapters", admin([this](const Request& q, Response& s) {
                    send_json(s, hf_adapters_json(trim(q.get_param_value("base")), trim(q.get_param_value("search"))));
                }));
    server_.Get(api + "/downloads", admin([this](const Request&, Response& s) { send_json(s, downloads_->list()); }));
    // What a download of the same request would still fetch (validated partial chunks and files already installed are
    // not counted), and the room: the dialog gates its Download button on this, not on the files' full size.
    server_.Post(api + "/downloads/estimate", admin([this](const Request& q, Response& s) {
                     send_json(s, downloads_->estimate(body_json(q)));
                 }));
    server_.Post(api + "/downloads", admin([this](const Request& q, Response& s) {
                     const Json request = body_json(q);
                     const Json job     = downloads_->create(request);
                     event("info", "download",
                           "download of " + job.value("repo", "") + " queued: " + std::to_string(job["files"].size()) +
                               " file(s), " + format_bytes(job.value("total", std::uint64_t{0})) + " into " +
                               job.value("target_dir", ""));
                     store_.update_settings([&](Settings& settings) {
                         settings.download_dir = json_or<std::string>(request, "dest_dir", settings.download_dir);
                     });
                     publish("settings", settings_to_json(store_.settings())); // the next dialog proposes that folder
                     send_json(s, job);
                 }));
    server_.Post(api + R"(/downloads/([0-9a-f]+)/(pause|resume|cancel))", admin([this](const Request& q, Response& s) {
                     const std::string id = q.matches[1].str(), action = q.matches[2].str();
                     event("info", "download", "download " + id + ": " + action + " requested from the launcher");
                     if (action == "pause") { downloads_->pause(id); }
                     if (action == "resume") { downloads_->resume(id); }
                     if (action == "cancel") { downloads_->cancel(id); }
                     send_json(s, downloads_->list());
                 }));
    server_.Delete(api + R"(/downloads/([0-9a-f]+))", admin([this](const Request& q, Response& s) {
                       if (!downloads_->remove(q.matches[1].str())) {
                           // Not finished, or cancelled and still letting go of its files: the page is told so.
                           send_error(s, 409, "not_removed",
                                      "that download is still running or stopping: cancel it, or try again in a moment");
                           return;
                       }
                       send_json(s, downloads_->list());
                   }));
}

void Launcher::register_update_routes(const std::string& api) {
    // Updates: models downloaded through the launcher, and Infernix itself.
    server_.Get(api + "/updates", admin([this](const Request&, Response& s) { send_json(s, model_updates_->state()); }));
    server_.Post(api + "/updates/check", admin([this](const Request&, Response& s) {
                     model_updates_->check();
                     send_json(s, model_updates_->state());
                 }));
    server_.Post(api + R"(/updates/([0-9a-f]+)/apply)", admin([this](const Request& q, Response& s) {
                     const std::optional<Json> update = model_updates_->update_for(q.matches[1].str());
                     if (!update) { throw std::invalid_argument("no update for that download"); }
                     // The plan the page displayed: a later check may have replaced the plan under the same job id.
                     const Json body = body_json(q);
                     if (!body.contains("latest_revision") || !body["latest_revision"].is_string()) {
                         throw std::invalid_argument("latest_revision (the revision the page shows) is required");
                     }
                     if (body["latest_revision"].get<std::string>() != update->value("latest_revision", "")) {
                         send_error(s, 409, "update_changed",
                                    "the update changed since it was shown: check for updates and review it again");
                         return;
                     }
                     // Files a running server has open cannot be replaced.
                     const std::string target = update->value("target_dir", "");
                     if (const std::string alias = loaded_from_folder(utf8_path(target)); !alias.empty()) {
                         throw std::invalid_argument(alias + " is loaded from that folder: unload it first");
                     }
                     Json files = Json::array();
                     for (const Json& file : update->value("files", Json::array())) {
                         files.push_back(file.value("path", ""));
                         // Deleted since the check (by hand, or on a disk that is gone): an update replaces files, it
                         // does not bring a deleted model back.
                         std::error_code error;
                         if (!std::filesystem::exists(utf8_path(target) / utf8_path(file.value("path", "")), error)) {
                             model_updates_->check();
                             send_error(s, 409, "update_changed",
                                        file.value("path", "") + " is no longer in " + target +
                                            ": download the model again from Discover if you want it back");
                             return;
                         }
                     }
                     // Exactly the previewed files at the previewed commit (not `main` as it is by now), into the
                     // folder they are installed in; they replace the installed ones all together once all arrived.
                     const Json job = downloads_->create({{"repo", update->value("repo", "")},
                                                          {"dest_dir", target},
                                                          {"files", files},
                                                          {"revision", update->value("latest_revision", "")},
                                                          {"replace", true}});
                     event("info", "download", "update of " + update->value("repo", "") + " queued: " +
                                                   std::to_string(files.size()) + " changed file(s)");
                     send_json(s, job);
                 }));
    server_.Get(api + "/infernix/release", admin([this](const Request&, Response& s) { send_json(s, infernix_update_->state()); }));
    server_.Post(api + "/infernix/update", admin([this](const Request&, Response& s) {
                     infernix_update_->download();
                     event("info", "launcher", "Infernix update download started");
                     send_json(s, infernix_update_->state());
                 }));
    server_.Post(api + "/infernix/install", admin([this](const Request&, Response& s) {
                     infernix_update_->install();
                     event("info", "launcher", "installing the Infernix update: the launcher stops and starts again");
                     send_json(s, infernix_update_->state());
                     // The answer goes out first; then an orderly stop (the model saves its caches) ends
                     // the process and the update script takes over. A member thread, joined by stop(), so a
                     // stop that finishes first never leaves it to use a destroyed launcher.
                     std::lock_guard lock(install_stopper_mutex_);
                     if (!install_stopper_.joinable() && !stopping_) {
                         install_stopper_ = std::thread([this] {
                             std::this_thread::sleep_for(std::chrono::milliseconds(500));
                             server_.stop();
                         });
                     }
                 }));
}

void Launcher::register_disk_routes(const std::string& api) {
    // Disk: deleting an artifact's files, a drafter, an n-gram volume, a LoRA adapter or an ablation sidecar.
    const auto check_confirm = [](const Request& q, const std::string& file_name) {
        if (json_or<std::string>(body_json(q), "confirm", "") != file_name) {
            throw std::invalid_argument("type the file name (" + file_name + ") to confirm");
        }
    };
    // Deletes `files`; the bytes actually freed (the page shows them). Throws, naming the first file left, if any is.
    // A link goes alone: the file it leads to, which another link of a Hugging Face cache may use, stays (IC-D380).
    struct Removed {
        std::uint64_t freed = 0;
        std::vector<std::string> kept; // the files that links led to
    };
    const auto remove_files = [this](const std::vector<std::filesystem::path>& files, const std::string& what) -> Removed {
        std::uint64_t freed = 0;
        std::vector<std::string> failed, kept;
        for (const std::filesystem::path& file : files) {
            std::error_code error;
            if (std::filesystem::is_symlink(std::filesystem::symlink_status(file, error))) {
                const std::string target = path_utf8(std::filesystem::weakly_canonical(file, error));
                if (std::filesystem::remove(file, error)) {
                    kept.push_back(target);
                } else {
                    failed.push_back(path_utf8(file) + (error ? " (" + error_text(error) + ")" : ""));
                }
                continue;
            }
            const std::uint64_t size = std::filesystem::file_size(file, error);
            if (error) {
                // Only a file that is not there is already gone; one that cannot be examined (storage that is not
                // answering, no permission) may well still be on disk, and is reported as not deleted.
                if (error != std::errc::no_such_file_or_directory && error != std::errc::not_a_directory) {
                    failed.push_back(path_utf8(file) + " (" + error_text(error) + ")");
                }
                continue;
            }
            if (std::filesystem::remove(file, error)) {
                freed += size;
            } else {
                failed.push_back(path_utf8(file) + (error ? " (" + error_text(error) + ")" : ""));
            }
        }
        event(failed.empty() ? "info" : "warn", "settings",
              "deleted " + what + " (" + format_bytes(freed) + " freed)" +
                  (kept.empty() ? "" : "; it was a link, and the file itself stays at " + kept.front()) +
                  (failed.empty() ? "" : "; could not delete: " + failed.front()));
        if (freed > 0 || !kept.empty()) { model_updates_->check(); } // an update found for a deleted file is none any more
        if (!failed.empty()) { throw std::runtime_error("could not delete " + failed.front()); }
        return {freed, std::move(kept)};
    };
    server_.Delete(api + R"(/models/([0-9a-f]{32})/files)", admin([this, check_confirm, remove_files](const Request& q, Response& s) {
                       std::vector<std::filesystem::path> files;
                       std::string file_name, key;
                       std::vector<std::filesystem::path> other_copies;
                       {
                           std::lock_guard lock(library_mutex_);
                           const ScannedModel* model = library_.model(q.matches[1].str());
                           if (model == nullptr) { throw std::invalid_argument("no model " + q.matches[1].str()); }
                           for (const std::filesystem::path& location : model->locations) {
                               if (!same_or_inside(location, model->path, 0)) { other_copies.push_back(location); }
                           }
                           key       = model->key;
                           file_name = model->file_name;
                           files     = {model->path};
                           files.insert(files.end(), model->part_files.begin(), model->part_files.end());
                           // .cpu-rates: what infernix-serve keeps beside the expert state.
                           for (const char* suffix : {".conversion.json", ".expert-state", ".expert-state.cpu-rates",
                                                      ".expert-state.cpu-rates-decode"}) {
                               std::filesystem::path sidecar = model->path;
                               sidecar += suffix;
                               files.push_back(sidecar);
                           }
                       }
                       // One snapshot, and the router's queued or starting load too (it acts up to 250 ms later):
                       // deleting the parts of a model that is starting leaves a half-deleted artifact.
                       const InstanceSnapshot instance = supervisor_->snapshot();
                       const auto names = [&key](const std::optional<std::string>& config) {
                           return config && artifact_key_of(*config) == key;
                       };
                       const bool loaded = instance.artifact_key == key ||
                                           (!instance.artifact.empty() && same_or_inside(instance.artifact, files.front(), 0));
                       if ((loaded && instance.state != InstanceState::Idle && instance.state != InstanceState::Failed) ||
                           (router_ && (names(router_->pending_model()) || names(router_->loading_model())))) {
                           throw std::invalid_argument(file_name + " is loaded or about to load: unload it first");
                       }
                       check_confirm(q, file_name);
                       Removed removed;
                       std::uint64_t& freed = removed.freed;
                       try {
                           removed = remove_files(files, file_name);
                       } catch (...) {
                           request_scan(); // some of the files may be gone: the library must say so
                           throw;
                       }
                       // The configurations belong to the artifact, which another copy of the file (another folder)
                       // still is: they stay while one remains.
                       bool another_copy = false;
                       for (const std::filesystem::path& copy : other_copies) {
                           std::error_code exists;
                           another_copy = another_copy || std::filesystem::exists(copy, exists);
                       }
                       if (!another_copy) {
                           for (const auto& [id, config] : store_.named_configs(key)) {
                               store_.erase_model_config(id);
                               freed += remove_prefix_cache(id);
                           }
                           store_.erase_model_config(key);
                           freed += remove_prefix_cache(key);
                           if (store_.forget_model(key)) { publish("settings", settings_to_json(store_.settings())); }
                           // The answer is the library without it, not the one of before the scan that follows.
                           std::lock_guard lock(library_mutex_);
                           std::erase_if(library_.models, [&key](const ScannedModel& model) { return model.key == key; });
                       }
                       request_scan();
                       Json answer = library_json();
                       answer["freed_bytes"] = freed;
                       answer["kept_files"]  = removed.kept;
                       send_json(s, answer);
                   }));
    server_.Delete(api + R"(/(drafters|ngram|adapters|sidecars)/([0-9a-f]{32}))", admin([this, check_confirm, remove_files](const Request& q, Response& s) {
                       // The files to delete; what a running server would name (an adapter: its folder or its
                       // weights file; a sidecar: its file); the name the user types to confirm.
                       std::vector<std::filesystem::path> files;
                       std::vector<std::filesystem::path> named_as;
                       std::filesystem::path folder;
                       std::string file_name;
                       const std::string kind = q.matches[1].str(), key = q.matches[2].str();
                       {
                           std::lock_guard lock(library_mutex_);
                           if (kind == "drafters") {
                               for (const ScannedDrafter& drafter : library_.drafters) {
                                   if (drafter.key == key) { files = named_as = {drafter.path}, file_name = drafter.file_name; }
                               }
                           } else if (kind == "ngram") {
                               for (const ScannedNgramVolume& volume : library_.ngram_volumes) {
                                   if (volume.key == key) { files = named_as = {volume.path}, file_name = volume.file_name; }
                               }
                           } else if (kind == "sidecars") {
                               for (const ScannedSidecar& sidecar : library_.sidecars) {
                                   if (sidecar.key != key) { continue; }
                                   // One file; a run's sidecar.safetensors takes its folder's name, and the
                                   // folder goes with it when nothing else is left in it.
                                   if (iequals(path_utf8(sidecar.path.filename()), "sidecar.safetensors")) {
                                       folder = sidecar.path.parent_path();
                                   }
                                   files     = {sidecar.path};
                                   named_as  = {sidecar.path};
                                   file_name = sidecar.name;
                               }
                           } else {
                               for (const ScannedAdapter& adapter : library_.adapters) {
                                   if (adapter.key != key) { continue; }
                                   folder    = adapter.path;
                                   files     = {adapter.path / "adapter_model.safetensors", adapter.path / "adapter_config.json"};
                                   named_as  = {adapter.path, files.front()};
                                   file_name = adapter.name;
                               }
                           }
                       }
                       if (files.empty()) { throw std::invalid_argument("no such file in the library"); }
                       // A running server may have it open.
                       const InstanceSnapshot instance = supervisor_->snapshot();
                       if (instance.state != InstanceState::Idle && instance.state != InstanceState::Failed) {
                           // An option's value may be given as `--flag=value`, and as a path relative to the folder the
                           // server runs in, which can differ from the data folder on takeover.
                           const auto names = [&instance](const std::string& arg, const std::filesystem::path& path) {
                               std::string value = arg;
                               if (arg.starts_with("--")) {
                                   const std::size_t equals = arg.find('=');
                                   if (equals == std::string::npos) { return false; }
                                   value = arg.substr(equals + 1);
                               }
                               if (iequals(value, path_utf8(path))) { return true; }
                               std::filesystem::path given = utf8_path(value);
                               if (given.is_relative()) { given = instance.working_dir / given; }
                               std::error_code error;
                               return std::filesystem::equivalent(given, path, error) && !error;
                           };
                           for (const std::string& arg : instance.argv) {
                               for (const std::filesystem::path& path : named_as) {
                                   if (names(arg, path)) {
                                       throw std::invalid_argument(file_name + " is in use by " + instance.alias + ": unload it first");
                                   }
                               }
                           }
                       }
                       check_confirm(q, file_name);
                       Removed removed;
                       std::uint64_t& freed = removed.freed;
                       try {
                           removed = remove_files(files, file_name);
                       } catch (...) {
                           request_scan();
                           throw;
                       }
                       if (!folder.empty()) {
                           // The adapter's or sidecar's folder goes too when nothing else is left in it.
                           std::error_code ignored;
                           if (std::filesystem::is_empty(folder, ignored)) { std::filesystem::remove(folder, ignored); }
                       }
                       {
                           // As for a model: the answer is the library without it.
                           std::lock_guard lock(library_mutex_);
                           const auto deleted = [&key](const auto& item) { return item.key == key; };
                           if (kind == "drafters") { std::erase_if(library_.drafters, deleted); }
                           if (kind == "ngram") { std::erase_if(library_.ngram_volumes, deleted); }
                           if (kind == "adapters") { std::erase_if(library_.adapters, deleted); }
                           if (kind == "sidecars") { std::erase_if(library_.sidecars, deleted); }
                       }
                       request_scan();
                       Json answer           = library_json();
                       answer["freed_bytes"] = freed;
                       answer["kept_files"]  = removed.kept;
                       send_json(s, answer);
                   }));
    // Converts an old-format sidecar (sidecar.json, ablate-direction-v2) to its .safetensors file, and points every
    // configuration that names it at the new file.
    server_.Post(api + R"(/old-sidecars/([0-9a-f]{32})/convert)", admin([this](const Request& q, Response& s) {
                     std::filesystem::path json;
                     std::string name;
                     {
                         std::lock_guard lock(library_mutex_);
                         for (const OldSidecar& old : library_.old_sidecars) {
                             if (old.key == q.matches[1].str()) { json = old.path, name = old.name; }
                         }
                     }
                     if (json.empty()) { throw std::invalid_argument("no such old sidecar in the library"); }
                     // One conversion at a time: two of the same sidecar would each publish and then clean up the
                     // other's output.
                     static std::mutex conversion_mutex;
                     std::lock_guard conversion(conversion_mutex);
                     const SidecarConversion done = convert_old_sidecar(json);
                     // The old name, however a configuration spells it (separators, case, relative to the data folder,
                     // where the server runs): the file has its new name by now, so the paths are compared.
                     const std::string old_name  = path_identity(json);
                     const std::size_t repointed = store_.rewrite_model_args([&](Args& args) {
                         bool changed = false;
                         for (const char* flag : {"--ablate", "--ablation-gate"}) {
                             const std::optional<std::string> value = flag_value(args, flag);
                             if (!value || path_identity(options_.data_dir / utf8_path(*value)) != old_name) { continue; }
                             set_flag(args, flag, path_utf8(done.target));
                             changed = true;
                         }
                         return changed;
                     });
                     event("info", "settings",
                           "Ablation sidecar " + name + " converted to " + path_utf8(done.target) +
                               (repointed ? "; " + std::to_string(repointed) + " configuration(s) now name it" : ""));
                     {
                         std::lock_guard lock(library_mutex_); // the answer no longer lists it as old
                         std::erase_if(library_.old_sidecars, [&json](const OldSidecar& old) { return old.path == json; });
                     }
                     request_scan();
                     send_json(s, {{"target", path_utf8(done.target)},
                                   {"kept_as", path_utf8(done.kept_as)},
                                   {"configs", repointed},
                                   {"library", library_json()}});
                 }));
}

void Launcher::register_key_routes(const std::string& api) {
    // API keys and sign-in.
    server_.Post(api + "/keys", admin([this](const Request& q, Response& s) {
                     const Json body        = body_json(q);
                     const std::string name = trim(json_or<std::string>(body, "name", ""));
                     if (name.empty()) { throw std::invalid_argument("a key needs a name"); }
                     ApiKey key;
                     const std::string secret = "inx-" + random_token(32);
                     key.id                   = lower(random_token(8));
                     key.name                 = name;
                     key.hash                 = sha256_hex(secret);
                     key.prefix               = secret.substr(0, 8);
                     key.scope                = json_or<std::string>(body, "scope", "api") == "admin" ? "admin" : "api";
                     key.created_at           = now_ms();
                     if (!store_.add_api_key(key)) {
                         throw std::invalid_argument("a key named \"" + name + "\" exists already: names are unique");
                     }
                     event("info", "settings", "API key \"" + name + "\" created (" + key.scope + ")");
                     publish("settings", settings_to_json(store_.settings()));
                     send_json(s, {{"key",
                                    {{"id", key.id},
                                     {"name", key.name},
                                     {"prefix", key.prefix},
                                     {"scope", key.scope},
                                     {"created_at", key.created_at},
                                     {"last_used_at", nullptr}}},
                                   {"secret", secret}});
                 }));
    server_.Delete(api + R"(/keys/([0-9a-z]+))", admin([this](const Request& q, Response& s) {
                       const std::string id = q.matches[1].str();
                       std::string name     = id;
                       for (const ApiKey& key : store_.settings().api_keys) {
                           if (key.id == id) { name = key.name; }
                       }
                       const std::optional<Store::KeyRemoval> removed = store_.remove_api_key(id);
                       if (!removed) { throw std::invalid_argument("no key " + id); }
                       {
                           // Its sign-ins end with it.
                           std::lock_guard lock(sessions_mutex_);
                           std::erase_if(sessions_, [&](const auto& entry) { return entry.second == id; });
                       }
                       event("info", "settings", "API key \"" + name + "\" revoked");
                       if (removed->closed_remote_admin) {
                           applied_remote_admin_ = false;
                           restart_required_     = restart_needed(store_.settings());
                           event("warn", "settings",
                                 "\"Manage from other computers\" was turned off with the last API key: without a key it would let "
                                 "every computer that reaches the launcher change its settings");
                       }
                       publish("settings", settings_to_json(store_.settings()));
                       send_json(s, {{"ok", true}, {"remote_admin_closed", removed->closed_remote_admin}});
                   }));
    // The session routes answer everyone (signing in is how a remote browser gets in), after the
    // checks against other web pages.
    server_.Get(api + "/session", [this](const Request& q, Response& s) {
        if (!page_checks(q, &s, false)) { return; }
        send_json(s, session_json(q));
    });
    server_.Post(api + "/session", [this](const Request& q, Response& s) {
        if (!page_checks(q, &s, false)) { return; }
        std::string secret;
        try {
            secret = trim(json_or<std::string>(parse_client_json(q.body), "key", ""));
        } catch (const Json::exception&) {
        } catch (const std::invalid_argument&) {
        }
        const std::optional<ApiKey> key = store_.use_api_key(secret);
        if (!key || key->scope != "admin") {
            event("warn", "settings", "a sign-in from " + q.remote_addr + " was refused");
            send_error(s, 401, "sign_in", "that is not an admin key of this launcher");
            return;
        }
        const std::string token = random_token(40);
        {
            std::lock_guard lock(sessions_mutex_);
            sessions_[token] = key->id;
        }
        event("info", "settings", "signed in from " + q.remote_addr + " with the key \"" + key->name + "\"");
        s.set_header("Set-Cookie", "infernix_session=" + token + "; Path=/; HttpOnly; SameSite=Strict; Max-Age=2592000");
        send_json(s, {{"required", !is_loopback(q.remote_addr)}, {"signed_in", true}, {"key_name", key->name}, {"key_id", key->id}});
    });
    server_.Delete(api + "/session", [this](const Request& q, Response& s) {
        if (!page_checks(q, &s, false)) { return; }
        {
            std::lock_guard lock(sessions_mutex_);
            sessions_.erase(session_cookie(q));
        }
        s.set_header("Set-Cookie", "infernix_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0");
        Json session         = session_json(q);
        session["signed_in"] = false;
        session["key_name"]  = nullptr;
        session["key_id"]    = nullptr;
        send_json(s, session);
    });
}

void Launcher::register_chat_routes(const std::string& api) {
    // Chats (the playground).
    server_.Get(api + "/chats", admin([this](const Request&, Response& s) { send_json(s, chats_.list()); }));
    server_.Get(api + R"(/chats/([A-Za-z0-9_-]{1,64}))", admin([this](const Request& q, Response& s) {
                    const std::optional<Json> chat = chats_.get(q.matches[1].str());
                    if (!chat) {
                        send_error(s, 404, "not_found", "no chat " + q.matches[1].str());
                        return;
                    }
                    send_json(s, *chat);
                }));
    // A save of a stored chat carries its `revision`; a save made from an older copy is refused (409 chat_changed).
    server_.Put(api + R"(/chats/([A-Za-z0-9_-]{1,64}))", admin([this](const Request& q, Response& s) {
                    try {
                        send_json(s, chats_.put(q.matches[1].str(), parse_client_json(q.body)));
                    } catch (const ChatConflict& conflict) { send_error(s, 409, "chat_changed", conflict.what()); }
                }));
    // Renames a chat in place, whatever copy of it the page holds: only the title (and update time) change.
    server_.Post(api + R"(/chats/([A-Za-z0-9_-]{1,64})/rename)", admin([this](const Request& q, Response& s) {
                     const Json body = body_json(q);
                     if (!body.contains("title") || !body["title"].is_string()) {
                         throw std::invalid_argument("a rename needs a title string");
                     }
                     try {
                         send_json(s, chats_.rename(q.matches[1].str(), body["title"].get<std::string>()));
                     } catch (const ChatMissing& missing) { send_error(s, 404, "not_found", missing.what()); }
                 }));
    // Deleting a chat that is not there succeeds; a file that cannot be removed is an error (502 failed).
    server_.Delete(api + R"(/chats/([A-Za-z0-9_-]{1,64}))", admin([this](const Request& q, Response& s) {
                       chats_.remove(q.matches[1].str());
                       send_json(s, {{"ok", true}});
                   }));
}

void Launcher::register_usage_routes(const std::string& api) {
    // Usage.
    server_.Get(api + "/usage", admin([this](const Request& q, Response& s) {
                    static const std::regex day(R"(\d{4}-\d{2}-\d{2})");
                    // Rows are bucketed by the launcher host's day; `today` lets a browser in another
                    // timezone build its date ranges on the same calendar.
                    const std::string today = local_day(now_ms());
                    const std::string to    = q.has_param("to") ? q.get_param_value("to") : today;
                    const std::string from = q.has_param("from") ? q.get_param_value("from")
                                                                 : add_days(today, -29);
                    if (!std::regex_match(from, day) || !std::regex_match(to, day) || !is_valid_day(from) ||
                        !is_valid_day(to)) {
                        throw std::invalid_argument("from and to are real calendar days, YYYY-MM-DD");
                    }
                    if (from > to) { throw std::invalid_argument("from is after to"); }
                    send_json(s, {{"from", from}, {"to", to}, {"today", today}, {"rows", usage_.rows(from, to)}});
                }));
}

void Launcher::register_fs_routes(const std::string& api) {
    // Folder and file picker (`files` lists files too). A POST though it changes nothing: it opens the path it is given,
    // and for \\computer\share Windows offers the user's sign-in to that computer. A browser sends a GET for any page's image
    // or link, without an Origin and to a LAN address without Sec-Fetch-Site; a POST always names its Origin (page_refusal).
    server_.Post(api + "/fs", admin([](const Request& q, Response& s) {
                     const Json body = body_json(q);
                     send_json(s, list_folder(json_or<std::string>(body, "path", ""), json_or<bool>(body, "files", false)));
                 }));
    server_.Post(api + "/fs/mkdir", admin([](const Request& q, Response& s) {
                     const std::string path = trim(json_or<std::string>(body_json(q), "path", ""));
                     if (path.empty()) { throw std::invalid_argument("no folder given"); }
                     std::error_code error;
                     std::filesystem::create_directories(utf8_path(path), error);
                     if (error) { throw std::invalid_argument("cannot create " + path + ": " + error_text(error)); }
                     send_json(s, list_folder(path, false));
                 }));
}

void Launcher::register_event_routes(const std::string& api) {
    // The event stream.
    server_.Get(api + "/events", admin([this](const Request&, Response& s) {
                    auto subscription = events_.subscribe();
                    // Subscribed first (nothing published from here is missed), the snapshots read after, and queued
                    // ahead of what was published meanwhile: an older snapshot never arrives after a newer event.
                    subscription->prepend({EventHub::format("hello", state_json()),
                                           EventHub::format("library", library_json()),
                                           EventHub::format("downloads", downloads_->list()),
                                           EventHub::format("activity", activity_json()),
                                           EventHub::format("metrics", supervisor_->metrics()),
                                           EventHub::format("infernix_release", infernix_update_->state()),
                                           EventHub::format("model_updates", model_updates_->state())});
                    s.set_header("Cache-Control", "no-cache");
                    s.set_header("X-Accel-Buffering", "no");
                    s.set_chunked_content_provider(
                        "text/event-stream",
                        [subscription](size_t, httplib::DataSink& sink) {
                            const std::optional<std::string> event = subscription->next(std::chrono::seconds(15));
                            if (!event) {
                                if (subscription->closed()) {
                                    sink.done();
                                    return true;
                                }
                                static constexpr std::string_view kPing = ": ping\n\n";
                                return sink.write(kPing.data(), kPing.size());
                            }
                            return sink.write(event->data(), event->size());
                        },
                        [subscription](bool) { subscription->close(); });
                }));
}


} // namespace infernix::launcher
