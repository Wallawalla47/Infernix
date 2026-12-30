#include "launcher/supervisor.h"

#include "launcher/args.h"
#include "serve/launcher_handoff.h"

#include <httplib.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace infernix::launcher {
namespace {

constexpr auto kStartingPoll   = std::chrono::milliseconds(250);
constexpr auto kServingPoll    = std::chrono::milliseconds(1000);
constexpr auto kWatchdogStop   = std::chrono::seconds(15);

// The work a server has done: prompt tokens computed, tokens generated and replayed, requests ended.
std::optional<std::uint64_t> progress_counter(const Json& metrics) {
    const Json totals = metrics.value("totals", Json::object());
    if (!totals.is_object()) { return std::nullopt; }
    std::uint64_t sum = 0;
    for (const char* key : {"computed_prefill_tokens", "output_tokens", "decode_tokens", "replayed_tokens", "requests"}) {
        sum += json_or<std::uint64_t>(totals, key, 0);
    }
    return sum;
}

// A file opened for reading, with its identity (volume and file id) and size from the same handle.
class OpenedLog {
public:
    explicit OpenedLog(const std::filesystem::path& file) {
#ifdef _WIN32
        handle_ = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            error_ = std::system_category().message(static_cast<int>(GetLastError()));
            return;
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(handle_, &info)) {
            error_ = std::system_category().message(static_cast<int>(GetLastError()));
            return;
        }
        identity_ = std::to_string(info.dwVolumeSerialNumber) + ":" + std::to_string(info.nFileIndexHigh) + ":" +
                    std::to_string(info.nFileIndexLow);
        size_ = (static_cast<std::uint64_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
#else
        fd_ = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            error_ = std::generic_category().message(errno);
            return;
        }
        struct stat status {};
        if (::fstat(fd_, &status) != 0) {
            error_ = std::generic_category().message(errno);
            return;
        }
        identity_ = std::to_string(status.st_dev) + ":" + std::to_string(status.st_ino);
        size_     = static_cast<std::uint64_t>(status.st_size);
#endif
    }
    ~OpenedLog() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) { CloseHandle(handle_); }
#else
        if (fd_ >= 0) { ::close(fd_); }
#endif
    }
    OpenedLog(const OpenedLog&)            = delete;
    OpenedLog& operator=(const OpenedLog&) = delete;

    [[nodiscard]] const std::optional<std::string>& error() const { return error_; }
    [[nodiscard]] const std::string& identity() const { return identity_; }
    [[nodiscard]] std::uint64_t size() const { return size_; }

    // Up to `count` bytes from `offset` (fewer at the end of the file or on a read error).
    [[nodiscard]] std::string read(std::uint64_t offset, std::size_t count) const {
        std::string out(count, '\0');
        std::size_t got = 0;
#ifdef _WIN32
        while (got < count) {
            OVERLAPPED at{};
            const std::uint64_t where = offset + got;
            at.Offset                 = static_cast<DWORD>(where & 0xFFFFFFFFULL);
            at.OffsetHigh             = static_cast<DWORD>(where >> 32);
            DWORD read                = 0;
            const DWORD ask = static_cast<DWORD>(std::min<std::size_t>(count - got, 1U << 30));
            if (!ReadFile(handle_, out.data() + got, ask, &read, &at) || read == 0) { break; }
            got += read;
        }
#else
        while (got < count) {
            const ssize_t read = ::pread(fd_, out.data() + got, count - got, static_cast<off_t>(offset + got));
            if (read < 0 && errno == EINTR) { continue; }
            if (read <= 0) { break; }
            got += static_cast<std::size_t>(read);
        }
#endif
        out.resize(got);
        return out;
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    std::optional<std::string> error_;
    std::string identity_;
    std::uint64_t size_ = 0;
};

} // namespace

LogFollowRead follow_log_file(const std::filesystem::path& file, LogFollowState& state, std::uint64_t backfill) {
    LogFollowRead result;
    const OpenedLog log(file);
    if (log.error()) {
        result.error = *log.error();
        return result;
    }
    const std::uint64_t size = log.size();
    bool skip_partial        = false;
    if (!state.started) {
        state.started  = true;
        state.identity = log.identity();
        state.offset   = size > backfill ? size - backfill : 0;
        skip_partial   = state.offset > 0;
    } else if (log.identity() != state.identity || size < state.offset) {
        // Another file under the name (rotated, at any size) or this one truncated: read from its start.
        state.identity   = log.identity();
        state.offset     = 0;
        result.restarted = true;
    }
    if (size == state.offset) { return result; }
    std::string chunk = log.read(state.offset, static_cast<std::size_t>(std::min<std::uint64_t>(size - state.offset, 1 << 20)));
    state.offset += chunk.size();
    if (skip_partial) {
        const std::size_t line_end = chunk.find('\n');
        chunk.erase(0, line_end == std::string::npos ? chunk.size() : line_end + 1);
    }
    result.text = std::move(chunk);
    return result;
}

std::string exit_status_meaning(int code, bool serving) {
    // infernix-serve's own exit statuses first. Status 1 is its startup failure; a server ended while
    // serving gets it too when another program ends it (taskkill /F, Task Manager).
    switch (code) {
    case 0: return "stopped";
    case 1: return serving ? "exited unexpectedly (status 1: ended by another program, or a fatal error)" : "failed to start";
    case 2: return "stopped: the inference engine failed";
    case 130: return "stopped before its orderly stop finished";
    default: break;
    }
    char hex[16];
    std::snprintf(hex, sizeof(hex), "0x%08X", static_cast<unsigned>(code));
#ifdef _WIN32
    // Windows' loader statuses: the server never ran (the launcher's error mode keeps the system's dialog away).
    // The release zip carries every DLL (candidates SV-01); a build of one's own needs the Visual C++ runtime as well.
    const auto unloadable = [&](const char* problem) {
        return std::string("could not start: ") + problem + " (" + hex +
               "). Download the Windows release zip from https://github.com/Wallawalla47/Infernix/releases/latest "
               "and keep all its DLLs beside infernix-serve.exe; a program built here also needs the latest Microsoft "
               "Visual C++ Redistributable (x64)";
    };
    switch (static_cast<unsigned>(code)) {
    case 0xC0000135u: return unloadable("a DLL it needs is missing");
    case 0xC0000139u: return unloadable("a DLL beside it is from another version");
    case 0xC000007Bu: return unloadable("a DLL it loads is damaged or not 64-bit");
    case 0xC0000142u: return unloadable("a DLL it loads failed to initialize");
    case 3: return "crashed: aborted (exit status 3)";
    case 0xC0000005u: return std::string("crashed: access violation (") + hex + ")";
    case 0xC000001Du: return std::string("crashed: illegal instruction (") + hex + ")";
    case 0xC0000094u: return std::string("crashed: integer division by zero (") + hex + ")";
    case 0xC00000FDu: return std::string("crashed: stack overflow (") + hex + ")";
    case 0xC0000374u: return std::string("crashed: heap corruption (") + hex + ")";
    case 0xC0000409u: return std::string("crashed: fail-fast or aborted (") + hex + ")";
    case 0xC0000017u: return std::string("crashed: out of memory (") + hex + ")";
    case 0xE06D7363u: return std::string("crashed: unhandled C++ exception (") + hex + ")";
    case 0xC000013Au: return std::string("was ended by Ctrl+C (") + hex + ")";
    case 0x40010004u: return std::string("was ended by another program or the system (") + hex + ")";
    default: break;
    }
    if ((static_cast<unsigned>(code) & 0xC0000000u) == 0xC0000000u) {
        return std::string("crashed (") + hex + ")";
    }
    return "exited with status " + std::to_string(code);
#else
    if (code > 128 && code < 128 + 65) {
        switch (code - 128) {
        case SIGSEGV: return "crashed: segmentation fault (SIGSEGV)";
        case SIGABRT: return "crashed: aborted (SIGABRT)";
        case SIGBUS: return "crashed: bus error (SIGBUS)";
        case SIGILL: return "crashed: illegal instruction (SIGILL)";
        case SIGFPE: return "crashed: arithmetic error (SIGFPE)";
        // systemd-oomd (on by default on Ubuntu 22.04+ and Fedora) kills by memory pressure and leaves no kernel
        // log line (Strata #4967).
        case SIGKILL:
            return "was killed (SIGKILL; under memory pressure, perhaps by the kernel's out-of-memory killer, "
                   "`journalctl -k`, or by systemd-oomd, `journalctl -u systemd-oomd`)";
        case SIGTERM: return "was terminated (SIGTERM)";
        default: return "was ended by signal " + std::to_string(code - 128);
        }
    }
    return "exited with status " + std::to_string(code);
#endif
}

const char* state_name(InstanceState state) noexcept {
    switch (state) {
    case InstanceState::Idle: return "idle";
    case InstanceState::Starting: return "starting";
    case InstanceState::Ready: return "ready";
    case InstanceState::Stopping: return "stopping";
    case InstanceState::Failed: return "failed";
    }
    return "idle";
}

Supervisor::Supervisor(LogBuffer& logs, Callbacks callbacks) : logs_(logs), callbacks_(std::move(callbacks)) {}

Supervisor::~Supervisor() { stop(std::chrono::seconds(30)); }

void Supervisor::notify() {
    cv_.notify_all();
    if (callbacks_.changed) { callbacks_.changed(); }
}

void Supervisor::start(const LaunchSpec& spec, std::shared_ptr<ChildProcess> existing,
                       const std::filesystem::path& log_file) {
    {
        std::lock_guard lock(mutex_);
        if (shutting_down_) { throw std::runtime_error("the launcher is shutting down"); }
        if (state_.state == InstanceState::Starting || state_.state == InstanceState::Ready ||
            state_.state == InstanceState::Stopping) {
            throw std::logic_error("an instance is already running");
        }
    }
    // The previous instance's monitor has recorded its end; its report (the changed callback reads the snapshot, and
    // handles a failure from it) finishes before this instance replaces the state, so the failure is reported as that
    // instance's, not as this one's start.
    if (monitor_.joinable()) { monitor_.join(); }
    std::uint32_t instance = 0;
    {
        std::lock_guard lock(mutex_);
        if (shutting_down_) { throw std::runtime_error("the launcher is shutting down"); }
        instance          = next_instance_++;
        state_            = {};
        state_.state      = existing ? InstanceState::Ready : InstanceState::Starting;
        state_.attached   = spec.controlled;
        state_.controlled = spec.controlled;
        state_.instance   = instance;
        state_.model_key    = spec.model_key;
        state_.artifact_key = spec.artifact_key;
        state_.working_dir  = spec.working_dir;
        state_.artifact     = spec.artifact;
        state_.config_name  = spec.config_name;
        state_.alias        = spec.alias;
        state_.name       = spec.name;
        state_.port       = spec.port;
        state_.port_retry = spec.port_retry;
        state_.started_at = now_ms();
        state_.phase      = "starting infernix-serve";
        if (existing) {
            state_.ready_at = state_.started_at;
            state_.phase = "ready (taken over)";
        }
        load_verdict_.reset();
        listening_ = false;
        // The ready line is an Info record: a --log-level above info hides it, and that server's /health is taken
        // as before (waiting 30 s for a line that never comes would slow every load).
        ready_line_expected_ = true;
        for (std::size_t i = 0; i + 1 < spec.args.size(); ++i) {
            if (spec.args[i] == "--log-level") {
                const std::string& level = spec.args[i + 1];
                ready_line_expected_ = level == "trace" || level == "debug" || level == "info";
            }
        }
        if (!existing) { state_.launch_device = device_selection(spec.args, spec.env); }
        state_.argv       = {path_utf8(spec.executable)};
        state_.argv.insert(state_.argv.end(), spec.args.begin(), spec.args.end());
        stop_requested_   = false;
        stop_forced_      = false;
        metrics_          = nullptr;
        serve_build_.reset(); // this executable's own build line sets it again
    }
    child_.reset();
    logs_.begin_instance(instance, spec.alias);
    logs_.add(instance, "info", "launcher", (existing ? "taking control of " : "loading ") + spec.alias +
              " on port " + std::to_string(spec.port));
    logs_.add(instance, "debug", "launcher", command_line_for_display(state_.argv));
    try {
        if (existing) {
            if (existing->exit_code()) { throw std::runtime_error("the server exited before takeover"); }
            child_ = std::move(existing);
        } else {
            auto env = spec.env;
            env.emplace_back(serve::kManagedServer, "1");
            child_ = ChildProcess::start(
                spec.executable, spec.args, spec.working_dir,
                [this, instance](std::string_view chunk) { logs_.append_output(instance, chunk); }, env);
        }
    } catch (const std::exception& error) {
        {
            std::lock_guard lock(mutex_);
            state_.state = InstanceState::Failed;
            state_.error = error.what();
        }
        logs_.add(instance, "error", "launcher", error.what());
        logs_.end_instance();
        notify();
        throw;
    }
    {
        std::lock_guard lock(mutex_);
        state_.pid = child_->pid();
    }
    monitor_ = std::thread([this, instance, log_file] { monitor(instance, log_file); });
    notify();
}

void Supervisor::attach(const AttachSpec& spec) {
    {
        std::lock_guard lock(mutex_);
        if (shutting_down_) { throw std::runtime_error("the launcher is shutting down"); }
        if (state_.state == InstanceState::Starting || state_.state == InstanceState::Ready ||
            state_.state == InstanceState::Stopping) {
            throw std::logic_error("an instance is already running");
        }
    }
    if (monitor_.joinable()) { monitor_.join(); }
    std::uint32_t instance = 0;
    {
        std::lock_guard lock(mutex_);
        if (shutting_down_) { throw std::runtime_error("the launcher is shutting down"); }
        instance            = next_instance_++;
        state_              = {};
        state_.state        = InstanceState::Starting;
        state_.attached     = true;
        state_.instance     = instance;
        state_.model_key    = spec.model_key;
        state_.alias        = spec.alias;
        state_.name         = spec.name;
        state_.port         = spec.port;
        state_.started_at   = now_ms();
        state_.phase        = "attaching to the infernix-serve on 127.0.0.1:" + std::to_string(spec.port);
        load_verdict_.reset();
        stop_requested_     = false;
        stop_forced_        = false;
        listening_          = true; // the server answering is the one named
        metrics_            = nullptr;
        serve_build_.reset();
    }
    child_.reset();
    logs_.begin_instance(instance, spec.alias);
    logs_.add(instance, "info", "launcher",
              "attaching to the infernix-serve on 127.0.0.1:" + std::to_string(spec.port) +
                  " (read-only: the launcher reads its state and routes requests to it, and never stops or restarts it)");
    logs_.add(instance, "info", "launcher",
              spec.log_file.empty()
                  ? std::string("its log stays in its own console (start it with --log-file and give that file here to "
                                "follow it)")
                  : "following its log file " + path_utf8(spec.log_file));
    monitor_ = std::thread([this, instance, port = spec.port, log = spec.log_file, read = spec.alias_read] { attach_monitor(instance, port, log, read); });
    notify();
}

bool Supervisor::wait_ready(AwakeClock::time_point deadline) {
    std::unique_lock lock(mutex_);
    const auto over = [this] { return state_.state != InstanceState::Starting || shutting_down_; };
    while (AwakeClock::now() < deadline && !cv_.wait_for(lock, std::chrono::milliseconds(500), over)) {}
    return state_.state == InstanceState::Ready && !shutting_down_;
}

void Supervisor::shutdown() {
    {
        std::lock_guard lock(mutex_);
        shutting_down_ = true;
    }
    cv_.notify_all();
}

void Supervisor::end_load(std::uint32_t instance, std::string kind, std::string message) {
    {
        std::lock_guard lock(mutex_);
        if (state_.instance != instance || state_.state != InstanceState::Starting || load_verdict_) { return; }
        load_verdict_.emplace(std::move(kind), std::move(message));
    }
    cv_.notify_all();
}

void Supervisor::stop(std::chrono::seconds timeout) {
    std::uint32_t instance = 0;
    std::string alias;
    bool was_ready = false;
    int port       = 0;
    {
        std::lock_guard lock(mutex_);
        alias     = state_.alias;
        was_ready = state_.state == InstanceState::Ready && child_ && !child_->exit_code();
        port      = state_.port;
        if (state_.attached && !state_.controlled &&
            (state_.state == InstanceState::Starting || state_.state == InstanceState::Ready)) {
            // Detached, never signalled: its monitor ends at once and the server keeps running.
            stop_requested_ = true;
            state_.state    = InstanceState::Stopping;
            state_.phase    = "detaching (the server keeps running)";
        } else if (!child_ || state_.state == InstanceState::Idle || state_.state == InstanceState::Failed) {
            // Nothing running; still reap a finished monitor below.
        } else if (child_->exit_code()) {
            // It ended by itself (a crash the monitor has yet to see): the monitor reports it as one.
        } else {
            stop_requested_ = true;
            state_.state    = InstanceState::Stopping;
            state_.phase    = "stopping (running requests are cancelled; the prefix cache is saved)";
        }
        instance = state_.instance;
    }
    if (was_ready && callbacks_.metrics) {
        // One last reading: requests that ended since the last poll (a switch follows the last one
        // at once) are counted from it.
        httplib::Client client("127.0.0.1", port);
        client.set_connection_timeout(std::chrono::seconds(1));
        client.set_read_timeout(std::chrono::seconds(2));
        const httplib::Headers headers = {{"Accept", "application/json"}};
        if (const auto response = client.Get("/metrics?format=json", headers); response && response->status == 200) {
            try {
                callbacks_.metrics(Json::parse(response->body));
            } catch (const std::exception&) {} // a reading the launcher cannot use does not hold up the stop
        }
    }
    if (child_ && !child_->exit_code()) {
        notify();
        logs_.add(instance, "info", "launcher", "stopping " + alias);
        const auto force = [this] {
            std::lock_guard lock(mutex_);
            stop_forced_ = true;
        };
        if (!child_->request_stop()) {
            logs_.add(instance, "warn", "launcher", "could not send the stop signal; ending the process");
            force();
            child_->kill();
        }
        if (!child_->wait_for(std::chrono::duration_cast<std::chrono::milliseconds>(timeout))) {
            logs_.add(instance, "warn", "launcher",
                      "infernix-serve did not stop within " + std::to_string(timeout.count()) + " s; ending it");
            force();
            child_->kill();
            if (!child_->wait_for(std::chrono::seconds(10))) { say_it_does_not_end(instance); }
        }
    }
    cv_.notify_all(); // an attached server's monitor waits on it between polls
    if (monitor_.joinable()) { monitor_.join(); }
    child_.reset();
}

namespace {

// The original console stays with the server in either mode. Start at the last 256 KiB of
// its log, settling a partial line before reading a replacement or truncated file.
struct AttachedLog {
    LogFollowState state;
    bool reported = false;

    void poll(LogBuffer& logs, std::uint32_t instance, const std::filesystem::path& file) {
        if (file.empty()) { return; }
        const LogFollowRead read = follow_log_file(file, state, 256 << 10);
        if (read.error) {
            if (!reported) {
                reported = true;
                logs.add(instance, "warn", "launcher", "cannot read " + path_utf8(file) + ": " + *read.error);
            }
            return;
        }
        if (read.restarted) { logs.settle_partial(); }
        if (!read.text.empty()) { logs.append_output(instance, read.text); }
    }
};

} // namespace

void Supervisor::attach_monitor(std::uint32_t instance, int port, std::filesystem::path log_file, bool alias_read) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    client.set_read_timeout(std::chrono::seconds(5));
    client.set_keep_alive(true);
    const std::string where = "127.0.0.1:" + std::to_string(port);
    using Clock = std::chrono::steady_clock;
    AttachedLog log;

    bool ready = false;
    int polls_since_identity = 0;
    int metrics_failures     = 0;
    Json last_card           = nullptr; // the model card as last read (first /v1/models entry)
    std::optional<Clock::time_point> unanswered_since;
    for (;;) {
        {
            std::unique_lock lock(mutex_);
            // end_load's verdict (an Unload while the server has not answered yet) ends the attach as a stop does.
            if (cv_.wait_for(lock, ready ? std::chrono::milliseconds(1000) : std::chrono::milliseconds(250),
                             [this, ready] { return stop_requested_ || shutting_down_ || (!ready && load_verdict_); })) {
                load_verdict_.reset();
                break;
            }
        }
        log.poll(logs_, instance, log_file);
        const auto now    = Clock::now();
        const auto health = client.Get("/health");
        if (health && health->status == 200) {
            unanswered_since.reset();
            if (!ready) {
                ready = true;
                {
                    std::lock_guard lock(mutex_);
                    state_.state    = InstanceState::Ready;
                    state_.ready_at = now_ms();
                    state_.phase    = "attached (read-only)";
                }
                logs_.add(instance, "info", "launcher", "the infernix-serve on " + where + " answers: attached");
                notify();
            }
            const httplib::Headers headers = {{"Accept", "application/json"}};
            // Another server may have taken the port since the attach (restarted, replaced): the model it advertises
            // is looked at again every ten seconds, and a different one ends the attachment.
            if (++polls_since_identity >= 10) {
                polls_since_identity = 0;
                std::string advertised;
                Json card = nullptr;
                if (const auto models = client.Get("/v1/models", headers); models && models->status == 200) {
                    try {
                        const Json list = Json::parse(models->body);
                        if (list.contains("data") && list.at("data").is_array() && !list.at("data").empty() &&
                            list.at("data").front().is_object() && list.at("data").front().value("id", Json()).is_string()) {
                            advertised = list.at("data").front().at("id").get<std::string>();
                            card       = list.at("data").front();
                        }
                    } catch (const Json::exception&) {}
                }
                // The same id may now describe another model (the server was restarted): the card the launcher lists
                // and describes follows what the server advertises.
                if (card.is_object() && card != last_card) {
                    last_card = card;
                    if (callbacks_.attached_card) {
                        try {
                            callbacks_.attached_card(instance, card);
                        } catch (const std::exception&) {}
                    }
                }
                std::string attached_as;
                {
                    std::lock_guard lock(mutex_);
                    attached_as = state_.alias;
                }
                if (!advertised.empty() && !alias_read) {
                    // /v1/models gave no id at attach: the first real one is adopted, not taken for a replacement.
                    alias_read = true;
                    std::lock_guard lock(mutex_);
                    state_.alias = advertised;
                } else if (!advertised.empty() && advertised != attached_as) {
                    const std::string error = "the server on " + where + " now advertises " + advertised + ", not " +
                                              attached_as + " it was attached as: the launcher detached; attach again";
                    {
                        std::lock_guard lock(mutex_);
                        state_.state    = InstanceState::Failed;
                        state_.error    = error;
                        state_.incident = "detached";
                        state_.phase    = "detached";
                        metrics_        = nullptr;
                    }
                    logs_.add(instance, "error", "launcher", error);
                    logs_.end_instance();
                    notify();
                    if (callbacks_.metrics) { callbacks_.metrics(Json(nullptr)); }
                    return;
                }
            }
            bool metrics_read = false;
            if (const auto response = client.Get("/metrics?format=json", headers); response && response->status == 200) {
                Json snapshot;
                try {
                    snapshot = Json::parse(response->body);
                } catch (const Json::exception&) {}
                if (snapshot.is_object()) {
                    metrics_read = true;
                    metrics_failures = 0;
                    {
                        std::lock_guard lock(mutex_);
                        metrics_ = snapshot;
                    }
                    if (callbacks_.metrics) {
                        try {
                            callbacks_.metrics(snapshot);
                        } catch (const std::exception&) {}
                    }
                }
            }
            // A server that answers /health but no longer gives metrics: after three polls the figures shown are
            // unknown, not the last ones as if current.
            if (!metrics_read && ++metrics_failures == 3) {
                {
                    std::lock_guard lock(mutex_);
                    metrics_ = nullptr;
                }
                if (callbacks_.metrics) { callbacks_.metrics(Json(nullptr)); }
            }
            continue;
        }
        // Not answering: within 30 s of attaching the attach fails; once attached, after the watchdog's hang timeout
        // the launcher detaches (it never ends a server it did not start). The figures shown are unknown after three
        // polls without an answer, whether /health or only the metrics failed, not the last ones as if current.
        if (++metrics_failures == 3) {
            {
                std::lock_guard lock(mutex_);
                metrics_ = nullptr;
            }
            if (callbacks_.metrics) { callbacks_.metrics(Json(nullptr)); }
        }
        if (!unanswered_since) { unanswered_since = now; }
        const WatchdogConfig watch = callbacks_.watchdog ? callbacks_.watchdog() : WatchdogConfig{};
        const int limit            = ready ? std::max(5, watch.hang_timeout_s) : 30;
        if (now - *unanswered_since < std::chrono::seconds(limit)) { continue; }
        const std::string why   = health ? "HTTP " + std::to_string(health->status) : httplib::to_string(health.error());
        const std::string error = ready ? "the attached infernix-serve on " + where + " stopped answering for " +
                                              std::to_string(limit) + " s (" + why + "): the launcher detached"
                                        : "nothing answered /health on " + where + " within " + std::to_string(limit) +
                                              " s (" + why + ")";
        {
            std::lock_guard lock(mutex_);
            state_.state = InstanceState::Failed;
            state_.error = error;
            if (ready) { state_.incident = "detached"; }
            state_.phase = ready ? "detached" : "attach failed";
            metrics_     = nullptr;
        }
        logs_.add(instance, "error", "launcher", error);
        logs_.end_instance();
        notify();
        if (callbacks_.metrics) { callbacks_.metrics(Json(nullptr)); }
        return;
    }
    // Detached (stop) or the launcher exits: the server keeps running.
    {
        std::lock_guard lock(mutex_);
        state_.state = InstanceState::Idle;
        state_.phase = "detached (the server keeps running)";
        metrics_     = nullptr;
    }
    logs_.add(instance, "info", "launcher", "detached from the infernix-serve on " + where + "; it keeps running");
    logs_.end_instance();
    notify();
    if (callbacks_.metrics) { callbacks_.metrics(Json(nullptr)); }
}

void Supervisor::monitor(std::uint32_t instance, const std::filesystem::path& log_file) {
    AttachedLog log;
    int port = 0;
    {
        std::lock_guard lock(mutex_);
        port = state_.port;
    }
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    client.set_read_timeout(std::chrono::seconds(5));
    // One kept-alive connection keeps a server worker for the polls however busy the others are.
    client.set_keep_alive(true);

    using Clock = std::chrono::steady_clock;
    // Unanswered polls in a row, and since when: a lock-up needs several (one failed poll right
    // after the computer wakes from sleep is not one).
    std::optional<Clock::time_point> unanswered_since;
    int unanswered_polls  = 0;
    bool reported_idle    = false;
    bool server_busy      = false; // requests in the server at its last answer
    Clock::time_point last_poll      = Clock::now();
    Clock::time_point progress_since = Clock::now();
    std::optional<std::uint64_t> progress;
    // The watchdog's verdict on this instance: its kind and the reason.
    std::optional<std::pair<std::string, std::string>> incident;
    // When /health first answered 200 while this instance had not yet logged that it listens (its own line).
    std::optional<Clock::time_point> health_unconfirmed_since;

    for (;;) {
        InstanceState state;
        {
            std::lock_guard lock(mutex_);
            state = state_.state;
        }
        if (const std::optional<int> code = child_->exit_code()) {
            // Its last lines (why it ended: infernix-serve logs a start failure and exits at once)
            // are read after the exit is seen. Not under the lock: each line passes observe().
            child_->wait_output(std::chrono::seconds(2));
            log.poll(logs_, instance, log_file); // a server that was taken over writes them to its --log-file
            std::string error;
            std::string warning;
            {
                std::lock_guard lock(mutex_);
                const bool expected = stop_requested_;
                state_.exit_code    = *code;
#ifdef __linux__
                if (*code == -1) { state_.exit_code.reset(); } // no wait status for another process's child
#endif
                state_.pid.reset();
                state_.usage.reset();
                if (expected) {
                    state_.state = InstanceState::Idle;
                    state_.phase = "stopped";
                    // Asked to stop, it still crashed or its engine failed on its own (while saving the
                    // prefix cache, say): reported, though the stop goes on as one.
                    const std::string meaning = exit_status_meaning(*code, true);
                    if (!stop_forced_ && (*code == 2 || meaning.starts_with("crashed"))) {
                        warning = "infernix-serve " + meaning + " while stopping";
                    }
                } else if (incident) {
                    error           = incident->second;
                    state_.state    = InstanceState::Failed;
                    state_.error    = error;
                    state_.incident = incident->first;
                    state_.phase    = incident->first == "cancelled" ? "load cancelled" : "ended by the watchdog";
                } else {
                    // The last error (or warning) record says why; else the exit status does. A start's
                    // last line says how far it got; a serving server's last line is only its last
                    // request, and an old warning is not why it ended now.
                    const bool serving = state != InstanceState::Starting;
                    std::string reason;
                    for (const LogRecord& record : logs_.recent(instance, 3, true)) {
                        if (!serving || record.t >= now_ms() - 10000) { reason = record.text; }
                    }
                    if (reason.empty() && !serving) {
                        for (const LogRecord& record : logs_.recent(instance, 1, false)) { reason = record.text; }
                    }
                    const std::string meaning = state_.exit_code ? exit_status_meaning(*code, serving) : "exited";
                    error = "infernix-serve " + meaning + (reason.empty() ? "" : ": " + reason);
                    state_.state = InstanceState::Failed;
                    state_.error = error;
                    if (state == InstanceState::Ready) { state_.incident = "crash"; }
                    state_.phase = state == InstanceState::Starting ? "failed to start" : "stopped unexpectedly";
                }
                metrics_ = nullptr;
            }
            if (!error.empty()) { logs_.add(instance, "error", "launcher", error); }
            if (!warning.empty()) { logs_.add(instance, "warn", "launcher", warning); }
            logs_.end_instance();
            notify();
            if (callbacks_.metrics) { callbacks_.metrics(Json(nullptr)); }
            return;
        }
        if (state == InstanceState::Starting && !incident) {
            {
                std::lock_guard lock(mutex_);
                if (load_verdict_) {
                    incident = std::move(load_verdict_);
                    load_verdict_.reset();
                }
            }
            if (incident) {
                logs_.add(instance, incident->first == "cancelled" ? "info" : "error", "launcher", incident->second + "; ending the load");
                {
                    std::lock_guard lock(mutex_);
                    state_.phase = "ending the load";
                }
                notify();
                child_->kill();
                child_->wait_for(std::chrono::seconds(10));
                continue;
            }
            if (auto response = client.Get("/health"); response && response->status == 200) {
                // Ready only once this instance logged 'listening on': another program listening on a fixed child
                // port answers /health too, long before infernix-serve fails to bind it (and exits). A server that
                // never logs the line (an older build) is taken after 30 s of answers while it runs.
                bool confirmed = false;
                bool quiet     = false;
                {
                    std::lock_guard lock(mutex_);
                    confirmed = listening_;
                    quiet     = !ready_line_expected_;
                }
                if (!confirmed && quiet) {
                    // The log level hides the line: what answers /health must also answer with infernix-serve's own
                    // metrics (an object with `live`), which another program on the port does not.
                    if (const auto metrics = client.Get("/metrics?format=json", httplib::Headers{{"Accept", "application/json"}});
                        metrics && metrics->status == 200) {
                        try {
                            const Json body = Json::parse(metrics->body);
                            confirmed       = body.is_object() && body.contains("live") && body["live"].is_object();
                        } catch (const Json::exception&) {}
                    }
                }
                if (!confirmed) {
                    if (!health_unconfirmed_since) { health_unconfirmed_since = Clock::now(); }
                    if (Clock::now() - *health_unconfirmed_since < std::chrono::seconds(30)) {
                        std::unique_lock lock(mutex_);
                        cv_.wait_for(lock, kStartingPoll, [this] { return stop_requested_; });
                        continue;
                    }
                }
                // A controlled server's restart may resolve another context (--max-context auto, an edited --config): its
                // card is read before the instance shows as ready. (A read-only attachment is re-read by attach_monitor.)
                bool controlled = false;
                {
                    std::lock_guard lock(mutex_);
                    controlled = state_.controlled;
                }
                if (controlled && callbacks_.attached_card) {
                    try {
                        if (const auto models = client.Get("/v1/models"); models && models->status == 200) {
                            const Json list = Json::parse(models->body);
                            if (list.contains("data") && list.at("data").is_array() && !list.at("data").empty() &&
                                list.at("data").front().is_object()) {
                                callbacks_.attached_card(instance, list.at("data").front());
                            }
                        }
                    } catch (const std::exception&) {}
                }
                {
                    std::lock_guard lock(mutex_);
                    // A cancel that arrived during the health request is read again at the top of the loop (it ends
                    // this instance), not published as ready first.
                    if (load_verdict_) { continue; }
                    if (state_.state == InstanceState::Starting) {
                        state_.state    = InstanceState::Ready;
                        state_.ready_at = now_ms();
                        state_.phase    = "ready";
                    }
                }
                progress_since = Clock::now();
                logs_.add(instance, "info", "launcher", "ready: " + snapshot().alias);
                notify();
                continue;
            }
            std::unique_lock lock(mutex_);
            cv_.wait_for(lock, kStartingPoll, [this] { return stop_requested_; });
            continue;
        }
        if (state == InstanceState::Ready && !incident) {
            log.poll(logs_, instance, log_file);
            const WatchdogConfig watch = callbacks_.watchdog ? callbacks_.watchdog() : WatchdogConfig{};
            httplib::Headers headers   = {{"Accept", "application/json"}};
            const auto response        = client.Get("/metrics?format=json", headers);
            const Clock::time_point now = Clock::now();
            // A long gap between polls (the computer slept): nothing ran meanwhile, so the stall
            // clock starts again.
            if (now - last_poll > std::chrono::seconds(15)) { progress_since = now; }
            last_poll = now;
            // An answer counts only when its body is a metrics object: a server that answers 200 with anything else
            // is as unresponsive as one that does not answer.
            Json snapshot;
            bool usable = false;
            if (response && response->status == 200) {
                try {
                    snapshot = Json::parse(response->body);
                    usable   = snapshot.is_object();
                } catch (const Json::exception&) {}
            }
            if (usable) {
                if (unanswered_since && reported_idle) {
                    logs_.add(instance, "info", "launcher", "infernix-serve answers again");
                }
                unanswered_since.reset();
                unanswered_polls = 0;
                reported_idle    = false;
                try {
                    {
                        std::lock_guard lock(mutex_);
                        metrics_ = snapshot;
                    }
                    // A stall: requests in the server, yet nothing processed for the stall timeout. An
                    // idle server (nothing running or waiting) never stalls.
                    const Json live         = snapshot.value("live", Json::object());
                    // The launcher's own count too: a server hung in the first step after an idle time has not yet
                    // published the request it took. One whose media the server still fetches or decodes is no stall:
                    // that has a limit of its own (--pending-timeout-ms).
                    const auto awaiting  = static_cast<std::uint64_t>(std::max(watch.awaiting, 0));
                    const auto preparing = json_or<std::uint64_t>(live, "preparing", 0);
                    const auto busy      = std::max<std::uint64_t>(
                        json_or<std::uint64_t>(live, "running", 0) + json_or<std::uint64_t>(live, "waiting", 0),
                        awaiting > preparing ? awaiting - preparing : 0);
                    server_busy             = busy > 0;
                    const auto counter      = progress_counter(snapshot);
                    if (busy == 0 || !counter || !progress || *counter != *progress) {
                        progress       = counter;
                        progress_since = now;
                    } else if (watch.enabled && watch.stall_timeout_s > 0 &&
                               now - progress_since >= std::chrono::seconds(watch.stall_timeout_s)) {
                        incident = {"stall", "infernix-serve stopped making progress: " + std::to_string(busy) +
                                                 " request(s) in it, yet no prompt or output token processed for " +
                                                 std::to_string(watch.stall_timeout_s) + " s"};
                    }
                } catch (const Json::exception&) {}
                // After the stall check and in a try of its own: the launcher's use of a reading (a field of an
                // unexpected type, say) neither blinds the watchdog nor ends this thread.
                if (callbacks_.metrics && snapshot.is_object()) {
                    try {
                        callbacks_.metrics(snapshot);
                    } catch (const std::exception&) {}
                }
            } else {
                if (!unanswered_since) { unanswered_since = now; }
                ++unanswered_polls;
                const bool long_enough = unanswered_polls >= 3 &&
                                         now - *unanswered_since >= std::chrono::seconds(watch.hang_timeout_s);
                const std::string why  = response ? "HTTP " + std::to_string(response->status) +
                                                       (response->status == 200 ? " without metrics" : "")
                                                  : httplib::to_string(response.error());
                if (watch.enabled && long_enough && (watch.busy || server_busy)) {
                    const auto silent = std::chrono::duration_cast<std::chrono::seconds>(now - *unanswered_since).count();
                    incident = {"hang", "infernix-serve stopped responding: no answer for " + std::to_string(silent) +
                                            " s with requests waiting on it (" + why + ")"};
                } else if (watch.enabled && long_enough && !reported_idle) {
                    // Idle: left running. A request that comes and waits on it ends it then.
                    reported_idle = true;
                    const std::string notice = "infernix-serve has not answered for " +
                                               std::to_string(watch.hang_timeout_s) + " s while idle (" + why +
                                               "); it is left running, and is restarted if a request waits on it";
                    logs_.add(instance, "warn", "launcher", notice);
                    if (callbacks_.notice) { callbacks_.notice(notice); }
                }
            }
            if (incident) {
                // Asked to stop in order first (it may still save its caches), then ended.
                logs_.add(instance, "error", "launcher", incident->second + "; ending it");
                {
                    std::lock_guard lock(mutex_);
                    state_.phase = "not responding: ending it";
                }
                notify();
                if (!child_->request_stop() || !child_->wait_for(kWatchdogStop)) {
                    child_->kill();
                    if (!child_->wait_for(std::chrono::seconds(10))) { say_it_does_not_end(instance); }
                }
                continue;
            }
            const std::optional<ProcessUsage> usage = child_->usage();
            {
                std::lock_guard lock(mutex_);
                state_.usage = usage;
            }
        }
        std::unique_lock lock(mutex_);
        cv_.wait_for(lock, kServingPoll, [this] { return stop_requested_; });
        if (stop_requested_) {
            // Wait for the process to end; the exit branch above reports it.
            lock.unlock();
            child_->wait_for(std::chrono::milliseconds(200));
        }
    }
}

void Supervisor::say_it_does_not_end(std::uint32_t instance) {
    const std::string notice = "infernix-serve (process " + std::to_string(child_->pid()) + ") was told to end and is still there, as when the "
                               "graphics driver hangs: the launcher waits for it and loads no other model meanwhile; if it stays, restart "
                               "the computer";
    logs_.add(instance, "error", "launcher", notice);
    if (callbacks_.notice) { callbacks_.notice(notice); }
}

void Supervisor::observe(const LogRecord& record) {
    if (record.source != "server") { return; }
    bool changed = false;
    {
        std::lock_guard lock(mutex_);
        if (record.instance != state_.instance) { return; }
        if (!serve_build_ && record.text.starts_with("build ")) { serve_build_ = record.text.substr(6); }
        if (record.text.starts_with("listening on ")) { listening_ = true; } // OperationalLog::server_ready
        // An attached server's log file starts with its earlier records: they are not this attach's phase.
        if (state_.state == InstanceState::Starting && record.level == "info" && !state_.attached) {
            std::string phase = record.text;
            if (phase.starts_with("engine | ")) { phase.erase(0, 9); }
            if (phase.size() > 200) { phase = phase.substr(0, 197) + "..."; }
            state_.phase = phase;
            changed      = true;
        }
    }
    if (changed) { notify(); }
}

InstanceSnapshot Supervisor::snapshot() const {
    std::lock_guard lock(mutex_);
    return state_;
}

Json Supervisor::metrics() const {
    std::lock_guard lock(mutex_);
    return metrics_;
}

std::pair<InstanceSnapshot, Json> Supervisor::snapshot_with_metrics() const {
    std::lock_guard lock(mutex_);
    return {state_, metrics_};
}

std::optional<std::string> Supervisor::serve_build() const {
    std::lock_guard lock(mutex_);
    return serve_build_;
}

} // namespace infernix::launcher
