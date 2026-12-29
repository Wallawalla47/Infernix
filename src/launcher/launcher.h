#pragma once

// The launcher service: one HTTP port for the web UI, its management API (/launcher/api) and the
// OpenAI- and Anthropic-compatible endpoints coding tools use. Requests name a model; the router
// loads it (draining the previous one), and the proxy forwards to the managed infernix-serve. The
// supervisor's watchdog reports crashes, lock-ups and stalls; the launcher restarts the model (at
// most kRestartLimit times in kRestartWindow) and records everything in its event log.

#include "launcher/artifact_scan.h"
#include "launcher/chats.h"
#include "launcher/data_lock.h"
#include "launcher/downloads.h"
#include "launcher/event_log.h"
#include "launcher/events.h"
#include "launcher/listener.h"
#include "launcher/log_buffer.h"
#include "launcher/proxy.h"
#include "launcher/router.h"
#include "launcher/serve_help.h"
#include "launcher/store.h"
#include "launcher/supervisor.h"
#include "launcher/telemetry.h"
#include "launcher/updates.h"
#include "launcher/usage.h"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace infernix::launcher {

// Both forms route by the server's advertised model id. Only read-only attachments block switching.
[[nodiscard]] inline bool is_attach_key(std::string_view key) noexcept {
    return key.starts_with("attached:") || key.starts_with("controlled:");
}

// Whether a request naming `name` (the empty name: when `empty_matches`) is for the server the launcher is attached to
// (ready or starting): its advertised id, or Claude Code's spelling of it. An explicit name that matches
// takes precedence over the library, for requests and for /props alike.
[[nodiscard]] bool names_attached_model(const InstanceSnapshot& instance, std::string_view name, bool empty_matches);

struct LauncherOptions {
    std::filesystem::path data_dir;
    std::optional<std::string> host;
    std::optional<int> port;
    std::optional<int> takeover_port;
    std::optional<std::filesystem::path> serve_executable;
    std::optional<std::filesystem::path> ui_dir;
    bool open_browser = true;
    std::string version;
    // The command-line arguments, for starting again after an update (restart_arguments).
    std::vector<std::string> restart_args;
    // Whether the listen address is one of this computer's (empty: a socket is bound to it), and how often it is asked
    // again while it is not. For tests, which have no address that comes and goes.
    std::function<bool(const std::string& host)> address_available;
    std::chrono::milliseconds address_retry = std::chrono::minutes(1);
    // How long a start goes on trying a port that is taken: after "Install and restart" the launcher before may still be closing it.
    std::chrono::milliseconds port_wait{0};
};

// The /v1/models list body for one page of model entries: OpenAI's `object` and `data`, Anthropic's
// `has_more`, `first_id` and `last_id`, and the same page again as a top-level `models`, the field
// Codex CLI's model-catalog refresh reads.
[[nodiscard]] Json models_list_body(Json page, bool has_more);

// The event line of a switch that ended in a ready model (Router::Switch): "switched from A to B in 24.1 s (waited
// 2.3 s, 2.1 s of it draining; stopping A 1.4 s; starting B until ready 20.4 s)", or "loaded B in ..." when no
// model ran.
[[nodiscard]] std::string switch_summary(const Router::Switch& timing);

class Launcher {
public:
    explicit Launcher(LauncherOptions options);
    ~Launcher();

    // Binds the listen address; false (with `error`) when it is taken or invalid.
    bool bind(std::string& error);
    // Serves until stop(); blocks. False when the listener failed on its own (an accept error), true after a stop().
    bool serve();
    // Orderly shutdown: the managed server is stopped (and saves its caches), downloads pause.
    void stop();

    [[nodiscard]] std::string ui_url() const;
    [[nodiscard]] std::string event_log_file() const;
    // Whether the loaded model saves its prefix cache when it is stopped, which can take a while. Any thread.
    [[nodiscard]] bool keeps_prefix_cache() const;
    // A line for the launcher's console, printed in order by the console writer: a console that does not
    // take output (a QuickEdit selection holds it) delays only that thread.
    void print_console(std::string line);

private:
    struct ProxyRecord {
        std::uint64_t id = 0;
        std::int64_t t   = 0;
        std::string method;
        std::string path;
        std::optional<std::string> model;
        std::optional<std::string> model_key;
        bool stream = false;
        int status  = 0;
        std::string state = "waiting";
        std::optional<std::int64_t> duration_ms;
        std::optional<std::string> error;
        std::string client;
        std::optional<std::string> key_name;
        std::optional<std::string> routed_by;
        std::optional<std::string> label; // the client's own X-Infernix-Request-Label, forwarded as it is
        Json progress = nullptr; // the server's live progress while it runs (RequestProgress)
        bool usage_counted = false;
        std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now(); // the duration's clock
        std::optional<std::string> alias; // the model id that served it, as it was when the request was routed
    };

    // Library and configurations. A configuration id is an artifact key (its default
    // configuration) or "<artifact key>@<8 hex>" (a named one).
    struct ConfigRef {
        std::string id;
        const ScannedModel* model = nullptr; // into library_ (the library lock held)
    };
    void request_scan();
    void scan_loop();
    // Moves the settings of a model whose file at a known path got a new id (Store::follow_artifacts).
    void follow_new_artifact_ids(const LibraryScan& scan);
    // The autoloader's thread: asks for the model to load at start once a scan finds it.
    void autoload();
    [[nodiscard]] Json library_json() const;
    [[nodiscard]] std::optional<ConfigRef> find_config_locked(const std::string& config_id) const;
    [[nodiscard]] std::vector<std::string> config_ids(const ScannedModel& model) const;
    [[nodiscard]] std::string config_name(const std::string& config_id) const;
    [[nodiscard]] std::string config_default_alias(const std::string& config_id, const ScannedModel& model,
                                                   const LibraryScan& scan) const;
    [[nodiscard]] Json model_config_json(const std::string& config_id, const ScannedModel& model,
                                         const LibraryScan& scan) const;
    [[nodiscard]] Args effective_args(const std::string& config_id, const ScannedModel& model,
                                      const LibraryScan& scan) const;
    [[nodiscard]] EnvVars effective_env(const std::string& config_id) const;
    [[nodiscard]] Args model_default_args(const ScannedModel& model, const LibraryScan& scan) const;
    // The context a configuration serves: its --max-context, or with --max-context auto the context the
    // loaded server resolved (its /metrics engine.max_context) and, before it loads, the model's native context
    // (what auto reaches with enough VRAM; 1,048,576 tokens for Qwen4-35B-A3B).
    [[nodiscard]] std::uint64_t advertised_context(const std::string& config_id, const ScannedModel& model,
                                                   const Args& args) const;
    // The configuration using this model id, if any.
    [[nodiscard]] std::optional<std::string> alias_owner(const std::string& alias) const;
    // POST /scripts/import: the script's server commands, matched to the library.
    [[nodiscard]] Json import_script_json(const std::string& text, const std::string& file_name) const;
    // POST /models/{id}/plan: infernix-serve --plan for these parameters, as a FitPlan; a plan not
    // finished within `timeout` is reported as not finished. The memory the loaded server holds counts as free
    // (loaded_memory), as it stops before another model loads.
    [[nodiscard]] Json fit_plan_json(const std::string& config_id, const ScannedModel& model, const Args& args,
                                     const EnvVars& env,
                                     std::chrono::milliseconds timeout = std::chrono::minutes(3)) const;
    // What the server that is ready holds, by its own metrics: its RAM, and its VRAM where it computes on the GPU that
    // `args` and `env` name. Zeros where it is not known (no server, one still loading, an older one).
    struct LoadedMemory {
        std::string alias; // empty: no server holds memory
        bool own       = false; // the configuration asked about is the loaded one
        bool other_gpu = false; // on another GPU, or one the launcher cannot place
        std::uint64_t vram = 0;
        std::uint64_t ram  = 0;
    };
    [[nodiscard]] LoadedMemory loaded_memory(const std::string& config_id, const Args& args, const EnvVars& env) const;
    [[nodiscard]] std::string effective_alias(const std::string& config_id, const ScannedModel& model,
                                              const LibraryScan& scan) const;
    // Not under the library lock: it may run --help and looks for the files the arguments name.
    [[nodiscard]] Json preview_json(const std::string& config_id, const ScannedModel& model, const std::string& alias,
                                    Args args, const EnvVars& env) const;
    [[nodiscard]] std::filesystem::path serve_executable() const;
    [[nodiscard]] ServeOptions serve_options() const;
    // infernix-serve's option table as the scan loop last read it (option_support.h): never waits for a capture, so
    // callers may hold the library lock. refresh_option_table reads it (may wait for --help; no lock held).
    [[nodiscard]] OptionTable option_table() const;
    void refresh_option_table();
    [[nodiscard]] std::optional<std::string> resolve_model(const std::string& name) const;

    // Model lifecycle and the watchdog's incidents.
    Router::Loaded load_model(const std::string& key);
    // Probe an external server and queue it only while idle. Read-only attachments block switching
    // and detach on Unload. Takeover supplies the initial process and retains its invocation for restarts.
    [[nodiscard]] std::string attach_server(int port, const std::filesystem::path& log_file, bool control);
    Router::Loaded attach_model(const std::string& key, std::shared_ptr<ChildProcess> existing = {});
    // Why `key` cannot be loaded now (an attached server is in use and `key` is not it), or nothing.
    [[nodiscard]] std::optional<std::string> attached_conflict(const std::string& key) const;
    // The attached server's /v1/models entry (its own, marked loaded) while one is attached and ready.
    [[nodiscard]] std::optional<Json> attached_entry() const;
    [[nodiscard]] Json instance_json() const;
    // Each takes its snapshot and publishes it in one step (threads publishing at once never publish an older state
    // after a newer one, which the UI would show until the next change).
    void publish_instance();
    void publish_library();
    void on_instance_changed(const InstanceSnapshot& snapshot);
    void handle_incident(const InstanceSnapshot& snapshot);
    // A load that did not fit ("vram" or "ram"): the error and the launch-parameter changes to try.
    void handle_load_failure(const InstanceSnapshot& snapshot, const std::string& kind);
    // Why a server that failed ended: its error and its last errors (load_failure_text).
    [[nodiscard]] std::string failure_detail(const InstanceSnapshot& snapshot) const;
    // Whether `snapshot` failed only because another program took its automatic port first, which
    // load_model retries on another port: nothing is reported for it.
    [[nodiscard]] bool port_retry_due(const InstanceSnapshot& snapshot) const;
    // While a model loads: ends the load when free RAM stays below Settings::load_ram_floor_mib.
    void guard_load_memory(const SystemReading& reading);
    // The alias of the running server when it was started from the artifact file inside `folder`; empty when none runs
    // or it runs from elsewhere. Judged by the path the process was started with, not by the copy a later scan
    // prefers among duplicates of the same artifact.
    [[nodiscard]] std::string loaded_from_folder(const std::filesystem::path& folder) const;

    // The event log.
    void event(const std::string& level, const std::string& category, const std::string& message,
               Json fields = nullptr);
    [[nodiscard]] std::filesystem::path log_dir() const;
    [[nodiscard]] Json log_paths_json() const;
    void apply_log_dir();
    // One public API request, for the event log (copied: a stream's log line is written after the
    // handler has returned).
    struct ApiCall {
        std::uint64_t id = 0; // the activity record's; 0 when refused before one
        std::chrono::steady_clock::time_point arrived;
        std::string method;
        std::string path;
        std::string client;
        std::string user_agent;
        std::uint64_t bytes_in = 0;
        std::optional<std::string> model; // the name the request gave
        std::optional<std::string> key;   // the model that served it
        std::optional<std::string> alias; // its model id when the request was routed
        bool stream  = false;
        bool proxied = false; // the proxy writes the line when the exchange ends
        bool quiet   = false; // a debug record (model lists, which tools poll)
        std::optional<std::string> error;
        std::optional<std::string> key_name;  // the API key it sent
        std::optional<std::string> routed_by; // name, route, pinned, loaded
        bool from_ui = false;                 // the launcher's own page (the chat)
    };
    [[nodiscard]] static ApiCall api_call(const httplib::Request& request); // when, who and what; no body yet
    void log_api_request(const ApiCall& call, int status, std::optional<std::int64_t> first_byte_ms, std::uint64_t bytes_out);
    void log_request_body(const ApiCall& call, const std::string& request_body, int status,
                          const std::string& response_body, bool truncated);

    // HTTP.
    void register_routes();
    void register_public_routes();
    // The management API (/launcher/api, management_routes.cpp): one registrar per area, called in this order
    // (httplib answers a request with the first route that matches it).
    void register_management_routes();
    void register_settings_routes(const std::string& api);
    void register_config_routes(const std::string& api);
    void register_status_routes(const std::string& api);
    void register_download_routes(const std::string& api);
    void register_update_routes(const std::string& api);
    void register_disk_routes(const std::string& api);
    void register_key_routes(const std::string& api);
    void register_chat_routes(const std::string& api);
    void register_usage_routes(const std::string& api);
    void register_fs_routes(const std::string& api);
    void register_event_routes(const std::string& api);
    // A management route's handler behind admin_allowed, its exceptions answered as JSON errors (400 for an
    // invalid argument or invalid JSON, 502 for any other failure).
    [[nodiscard]] httplib::Server::Handler admin(httplib::Server::Handler handler);
    // The management API: this computer, or (remote management on since the start) anyone while no key exists and
    // an admin key or its sign-in once one does; always after page_checks. Otherwise the error is written (401 "sign_in" when signing in helps).
    bool admin_allowed(const httplib::Request& request, httplib::Response& response);
    // The checks against other web pages (Origin) and DNS rebinding (Host); writes a 403 when given
    // a response.
    bool page_checks(const httplib::Request& request, httplib::Response* response, bool has_key) const;
    // The admin key a request presents or is signed in with.
    std::optional<ApiKey> admin_key(const httplib::Request& request);
    Json session_json(const httplib::Request& request);
    // A request may use the models: it sent a key (named in `call`), it comes from the launcher's own page, or no keys
    // exist and, with CORS off, the browser does not say it comes from another page. Otherwise the error is written.
    bool client_authorized(const httplib::Request& request, httplib::Response& response, bool anthropic, ApiCall& call);
    // The launcher's own page: same origin, and a Host the management API would accept.
    [[nodiscard]] bool from_own_page(const httplib::Request& request);
    // Sent by this computer, not forwarded by a proxy (http_access.h).
    [[nodiscard]] static bool local_request(const httplib::Request& request);
    // Before a body is read: a computer that may not send the request is refused without it, and the management routes
    // but the chats take small bodies only.
    httplib::Server::HandlerResponse check_before_body(const httplib::Request& request, httplib::Response& response);
    // Adds the listen address once this computer has it (serve, while it is missing).
    void watch_address();
    // Where a request naming `name` goes: pinned model, a route, a model id, or the unknown-name
    // policy; `routed_by` says which.
    [[nodiscard]] std::optional<std::string> route_request(const std::string& name, std::string& routed_by) const;
    // The folder of the prefix cache files it keeps, in its data folder.
    static constexpr std::string_view kPrefixCacheFolder = "launcher-prefix-cache";
    [[nodiscard]] std::optional<std::filesystem::path> prefix_cache_file(const std::string& config_id, const Args& args) const;
    // Where the launcher keeps that configuration's prefix cache, whether or not it keeps one now.
    [[nodiscard]] std::filesystem::path prefix_cache_path(const std::string& config_id) const;
    // Deletes it, for a configuration that is gone; the bytes freed.
    std::uint64_t remove_prefix_cache(const std::string& config_id);
    // A configuration's own parameters completed with what the launcher adds to them (prefix_cache_file, whose folder is
    // created): what a load, its preview, its plan and an exported script all pass. The managed flags are not among them.
    [[nodiscard]] Args completed_args(const std::string& config_id, Args args) const;
    std::function<void(const ProxyOutcome&)> exchange_finished(const httplib::Request& request, ApiCall& call,
                                                               std::function<void(const ProxyOutcome&)> finished);
    void proxy_after_load(const httplib::Request& request, httplib::Response& response, AcquireLease acquire,
                          StreamDialect dialect, const std::string& loading_note, ApiCall& call,
                          std::function<void(const ProxyOutcome&)> finished);
    void handle_generation(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    void handle_stateful(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    void handle_models(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    // llama-server's router API (Settings.llamacpp_api): /props, /models/load, /models/unload and
    // /models/sse, answered from the launcher's own state; generation stays on the /v1 routes.
    void handle_props(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    void handle_models_load(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    void handle_models_unload(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    void handle_models_sse(const httplib::Request& request, httplib::Response& response, ApiCall& call);
    // A configuration as llama-server's GET /props describes its loaded model, without loading it.
    // Not under the library lock: it may run --help.
    [[nodiscard]] Json props_json(const std::string& config_id, const ScannedModel& model, const Args& args,
                                  const std::string& alias) const;
    // A /models/sse event: `model_status` (loading, loaded, unloaded with a failed load's exit
    // code) or, for the model "*", `models_reload` when the list changes.
    void publish_model_event(const std::string& model, const std::string& event, Json data = nullptr);
    void proxy(const httplib::Request& request, httplib::Response& response, std::shared_ptr<Router::Lease> lease,
               ApiCall& call, std::function<void(const ProxyOutcome&)> finished);
    // `claude_code`: the id is Claude Code's spelling of the model ("<model id>:claude-code") unless
    // the model id already passes its filter.
    [[nodiscard]] Json model_entry(const std::string& config_id, const ScannedModel& model, const LibraryScan& scan,
                                   bool claude_code = false) const;

    // Proxy activity.
    std::uint64_t activity_begin(const httplib::Request& request, const ApiCall& call);
    // The server's metrics: running requests' progress and finished requests' usage, matched to
    // activity records by the X-Infernix-Proxy-Id each was forwarded with.
    void absorb_metrics(const Json& metrics);
    void activity_update(std::uint64_t id, const std::string& state, int status, const std::optional<std::string>& error);
    [[nodiscard]] Json activity_json() const;

    // Events.
    void publish(const std::string& name, const Json& data);
    // Publishes the new log and event records to the web UI and writes the server's log file, every
    // 150 ms until stop() has ended everything that logs.
    void flush_logs_loop();
    void toast(const std::string& level, const std::string& message);
    [[nodiscard]] Json state_json() const;
    [[nodiscard]] Json hf_files_json(const std::string& repo) const;
    // The LoRA adapters on the Hub for a base model: Harness Hub's first, then the most downloaded.
    [[nodiscard]] Json hf_adapters_json(const std::string& base, const std::string& search) const;
    void download_finished(const std::filesystem::path& dest_dir, const std::filesystem::path& target_dir);

    static constexpr std::size_t kRestartLimit = 3;
    static constexpr std::chrono::minutes kRestartWindow{15};
    // Request and response bodies kept per request when Settings::log_bodies is on.
    static constexpr std::size_t kBodyCaptureLimit = 16u << 20;

    LauncherOptions options_;
    DataDirLock data_lock_; // before anything reads or changes the data folder
    Store store_;
    EventLog event_log_;
    LogBuffer logs_;
    std::mutex log_dir_mutex_; // apply_log_dir: the compare, the member and both set_dir calls
    std::filesystem::path applied_log_dir_;
    EventHub events_;
    EventHub model_events_; // llama.cpp's /models/sse
    Json catalog_;

    mutable std::mutex option_table_mutex_;
    OptionTable option_table_; // option_table_mutex_
    std::map<std::string, bool, std::less<>> option_takes_value_; // option_table_mutex_: each option of its --help
    mutable std::mutex library_mutex_;
    LibraryScan library_;
    bool scanning_ = false;
    std::string library_digest_;
    std::condition_variable scan_cv_;
    bool scan_requested_ = true;

    std::unique_ptr<Supervisor> supervisor_;
    std::unique_ptr<Router> router_;
    std::unique_ptr<Telemetry> telemetry_;
    std::unique_ptr<Downloads> downloads_;

    mutable std::mutex activity_mutex_;
    std::deque<ProxyRecord> activity_;
    std::uint64_t next_activity_ = 1;
    // The first activity id that a request of the current attachment can have, and when it was asked for (Unix ms):
    // attach_server.
    std::uint64_t attached_from_activity_ = 1;
    std::int64_t attached_since_          = 0;
    // The server's request rows already counted in the usage book ("<instance>:<id>").
    std::set<std::string> counted_rows_;
    std::deque<std::string> counted_order_;
    // Whose the latest requests are and for which model, by id. The activity list is for display and forgets finished requests above a
    // hundred, which a row of the server may still name; a request can have several rows (each question of a decision has one).
    struct Caller {
        std::string client;
        std::optional<std::string> model_key;
    };
    std::map<std::uint64_t, Caller> callers_; // the latest 4,096 at most

    std::mutex pending_logs_mutex_;
    std::vector<LogRecord> pending_logs_;
    std::vector<EventRecord> pending_events_;
    std::atomic<bool> stop_flushing_{false};

    // The console writer's queue, shared with its thread: stop() waits for it a few seconds and then leaves it (a
    // console held by a QuickEdit selection would otherwise hold up the exit), and the thread keeps the queue alive.
    struct ConsoleQueue {
        std::mutex mutex;
        std::condition_variable cv;
        std::vector<std::string> lines;
        bool stopping = false;
        bool done     = false; // the writer printed everything and ended
    };
    // The writer: touches only its queue and stdout.
    static void console_loop(const std::shared_ptr<ConsoleQueue>& queue);
    std::shared_ptr<ConsoleQueue> console_ = std::make_shared<ConsoleQueue>();

    // The servers attach_server was asked to attach, by their router key, and each one's own /v1/models entry.
    mutable std::mutex attach_mutex_;
    std::map<std::string, AttachSpec> attach_specs_;
    std::map<std::string, Json> attach_entries_;

    // The instance transitions already reported, the latest incident and the recent restarts.
    mutable std::mutex incident_mutex_;
    std::uint32_t seen_instance_ = 0;
    InstanceState seen_state_    = InstanceState::Idle;
    Json last_incident_          = nullptr;
    std::map<std::string, std::deque<std::chrono::steady_clock::time_point>> restarts_; // by configuration
    int low_ram_samples_ = 0; // telemetry thread only
    std::uint32_t low_ram_instance_ = 0; // the instance those samples were taken during

    // Sign-ins of admin keys (cookie token -> key id), until the launcher stops.
    std::mutex sessions_mutex_;
    std::map<std::string, std::string> sessions_;

    UsageBook usage_;
    ChatStore chats_;
    std::unique_ptr<ModelUpdates> model_updates_;
    std::unique_ptr<InfernixUpdate> infernix_update_;

    std::atomic<bool> restart_required_{false};
    std::atomic<bool> stopping_{false};
    std::mutex stop_mutex_;
    bool stopped_ = false;
    std::thread scanner_;
    std::thread autoloader_; // settings.autoload: loads the model once a scan has found it (autoload)
    bool said_waiting_ = false; // autoloader_'s alone: its wait is in the event log
    std::string scan_failure_;  // scanner_'s alone: why the last scan failed, as the event log has it
    std::mutex publish_instance_mutex_; // publish_instance (taken with no other launcher lock held)
    std::mutex publish_library_mutex_;  // publish_library (likewise)
    std::mutex install_stopper_mutex_;
    std::thread install_stopper_; // POST /infernix/install: stops the server after the answer went out
    std::thread log_flusher_;
    std::thread console_writer_;
    Listener server_;
    std::string bound_host_; // the listen address asked for, which the server has unless address_missing_
    // The listen address is not one of this computer's (yet): the server is on 127.0.0.1, and address_watch_ waits.
    std::atomic<bool> address_missing_{false};
    std::mutex address_mutex_;
    std::condition_variable address_cv_;
    std::thread address_watch_;
    int bound_port_ = 0;
    // The settings the listener runs with (bind): a save differing from them asks for a restart. Remote management
    // (remote_admin_open) closes with the save that turns it off and then stays closed until the next start.
    bool applied_cors_         = false;
    std::atomic<bool> applied_remote_admin_{false};
    std::atomic<bool> bound_{false}; // bind has set what restart_needed reads
    [[nodiscard]] bool restart_needed(const Settings& desired) const;
};

} // namespace infernix::launcher
