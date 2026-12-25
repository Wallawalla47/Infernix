#include "infernix_build_id.h"

#include "product/config/config_file.h"
#include "product/logging/logging.h"
#include "product/logging/engine_diagnostics.h"
#include "product/logging/startup_log.h"
#include "serve/operational_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/launcher_handoff.h"
#include "serve/plan_report.h"
#include "serve/serve_options.h"
#include "serve/session_end.h"
#include "infernix/option_table.h"
#include "serve/stop_control.h"

#include "infernix/engine.h"

#include <spdlog/logger.h>

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#    include <windows.h>
#else
#    include <pthread.h>
#endif

namespace {

using infernix::serve::StopControl;
using infernix::serve::StopEvent;

// Routes console and signal events to the StopControl and withdraws an unconfirmed Ctrl+C once
// its window passes. Events arrive on a thread of their own (the Windows console-control thread or
// the POSIX signal thread), never inside a signal handler, so handling may lock and log.
class StopEvents {
public:
    explicit StopEvents(StopControl& control) : control_(control) {
        timer_ = std::thread([this] { run_timer(); });
        std::lock_guard lock(target_mutex());
        target() = this;
    }

    ~StopEvents() {
        {
            std::lock_guard lock(target_mutex());
            target() = nullptr;
        }
        {
            std::lock_guard lock(mutex_);
            done_ = true;
        }
        wake_.notify_all();
        timer_.join();
        control_.finish();
    }

    StopEvents(const StopEvents&)            = delete;
    StopEvents& operator=(const StopEvents&) = delete;

    // Returns false when nothing handles `event`: the caller then applies its default action.
    static bool dispatch(StopEvent event) {
        std::lock_guard lock(target_mutex());
        StopEvents* const events = target();
        if (events == nullptr) { return false; }
        const bool handled = events->control_.handle(event, StopControl::Clock::now());
        {
            std::lock_guard timer_lock(events->mutex_);
            events->changed_ = true;
        }
        events->wake_.notify_all();
        return handled;
    }

private:
    // Never destroyed: an event may still arrive while the process exits.
    static std::mutex& target_mutex() {
        static auto* const mutex = new std::mutex();
        return *mutex;
    }

    static StopEvents*& target() {
        static StopEvents* events = nullptr;
        return events;
    }

    void run_timer() {
        std::unique_lock lock(mutex_);
        while (!done_) {
            changed_ = false;
            lock.unlock();
            const std::optional<StopControl::Clock::time_point> deadline =
                control_.expire(StopControl::Clock::now());
            lock.lock();
            const auto woken = [this] { return done_ || changed_; };
            if (deadline) {
                // expire() withdraws only after the deadline, so wake just past it.
                wake_.wait_until(lock, *deadline + std::chrono::milliseconds(1), woken);
            } else {
                wake_.wait(lock, woken);
            }
        }
    }

    StopControl& control_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool done_    = false;
    bool changed_ = false;
    std::thread timer_;
};

class ServingScope {
public:
    ServingScope(StopControl& control, infernix::serve::HttpServer& server) : control_(control) {
        control_.serve([&server] { server.stop(); });
    }

    ~ServingScope() { control_.end_serving(); }

    ServingScope(const ServingScope&)            = delete;
    ServingScope& operator=(const ServingScope&) = delete;

private:
    StopControl& control_;
};

#ifdef _WIN32
// A Ctrl+C with console text selected copies it and never reaches the process. Closing the console
// window terminates the process as soon as this handler returns, so the close blocks here while
// the stop runs; Windows ends the process anyway about 5 seconds after the close, and an
// unfinished prefix-cache save leaves the previous file in place.
BOOL WINAPI handle_console_event(DWORD event) {
    switch (event) {
    case CTRL_C_EVENT:
        return StopEvents::dispatch(StopEvent::Interrupt) ? TRUE : FALSE;
    case CTRL_BREAK_EVENT:
        return StopEvents::dispatch(StopEvent::Terminate) ? TRUE : FALSE;
    case CTRL_CLOSE_EVENT:
        if (!StopEvents::dispatch(StopEvent::Terminate)) { return FALSE; }
        Sleep(INFINITE);
        return TRUE;
    default:
        return FALSE;
    }
}

void install_stop_handlers() { SetConsoleCtrlHandler(handle_console_event, TRUE); }

// A sign-out or a shutdown stops the server as Ctrl+Break does (this program has loaded user32.dll, so its console
// handler is not told of them). Windows may end the process as soon as the window's message has returned, so it
// returns only when main is done: declare this before the server and its Engine, whose end saves the prefix cache.
class SessionEndStop {
public:
    explicit SessionEndStop(bool saves_prefix_cache)
        : window_(
              [this] {
                  if (!StopEvents::dispatch(StopEvent::Terminate)) { return; } // nothing served yet, or any more
                  std::unique_lock lock(mutex_);
                  ended_cv_.wait(lock, [this] { return ended_; });
              },
              [saves_prefix_cache] { return saves_prefix_cache; }, {.title = L"infernix-serve"}) {}
    ~SessionEndStop() {
        {
            std::lock_guard lock(mutex_);
            ended_ = true;
        }
        ended_cv_.notify_all();
    } // then window_, once its message has returned

private:
    std::mutex mutex_;
    std::condition_variable ended_cv_;
    bool ended_ = false;
    infernix::serve::SessionEndWindow window_; // last: destroyed first
};
#else
// SIGINT, SIGTERM and SIGHUP are blocked before any other thread starts, so every thread inherits the
// mask and only this thread receives them, outside signal-handler context. A closed terminal (SIGHUP) stops the
// server as SIGTERM does, unless the server was started to outlive it (nohup): an ignored signal is left alone, as a
// blocked one would still reach sigwait.
void install_stop_handlers() {
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    struct sigaction hangup {};
    if (sigaction(SIGHUP, nullptr, &hangup) != 0 || hangup.sa_handler != SIG_IGN) { sigaddset(&signals, SIGHUP); }
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::thread([signals] {
        for (;;) {
            int signal = 0;
            if (sigwait(&signals, &signal) != 0) { continue; }
            const StopEvent event = signal == SIGINT ? StopEvent::Interrupt : StopEvent::Terminate;
            if (StopEvents::dispatch(event)) { continue; }
            // Nothing is served yet or any more: the default action ends the process.
            std::signal(signal, SIG_DFL);
            sigset_t only;
            sigemptyset(&only);
            sigaddset(&only, signal);
            pthread_sigmask(SIG_UNBLOCK, &only, nullptr);
            std::raise(signal);
            // Only process 1 of a container comes back from that: the kernel gives it no default action. It ends with
            // the status a shell reports for the signal.
            std::_Exit(128 + signal);
        }
    }).detach();
}
#endif

// Identity of this exact binary for the persisted prefix cache and for clients that keep results by
// server (`engine.build` of GET /metrics?format=json): the build id alone repeats for every uncommitted
// build, so the executable's size and modification time are included and any rebuild invalidates a
// saved cache whose bytes it may compute differently.
std::string binary_identity(const char* argv0) {
    std::string out;
#ifdef INFERNIX_BUILD_ID
    out = INFERNIX_BUILD_ID;
#endif
    std::error_code error;
#ifdef _WIN32
    // argv[0] is whatever the shell typed, which for a PATH launch is not a path to this file.
    (void)argv0;
    std::wstring module(MAX_PATH, L'\0');
    DWORD length = 0;
    while ((length = GetModuleFileNameW(nullptr, module.data(),
                                        static_cast<DWORD>(module.size()))) == module.size()) {
        module.resize(module.size() * 2);
    }
    module.resize(length);
    const std::filesystem::path self(module);
#else
    std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error) { self = std::filesystem::absolute(argv0, error); }
#endif
    const auto size = std::filesystem::file_size(self, error);
    if (!error) { out += ";size=" + std::to_string(size); }
    const auto time = std::filesystem::last_write_time(self, error);
    if (!error) { out += ";mtime=" + std::to_string(time.time_since_epoch().count()); }
    return out;
}

// --plan FILE: the Engine's sizing of the start these options describe (infernix::Engine::plan), as
// JSON in FILE. No port is bound and no weight is loaded; the Engine's diagnostics (its RAM plan) are
// logged as a start logs them.
int run_plan(const infernix::serve::ServeOptions& options, const std::shared_ptr<spdlog::logger>& logger) {
    using namespace infernix::serve;
    std::string body;
    int status = kPlanFailedExitStatus;
    try {
        const infernix::EnginePlan plan = infernix::Engine::plan(
            make_engine_options(options, {}, infernix::product::engine_diagnostic_observer(logger)));
        // The start would refuse these once its model has loaded: no plan of it.
        refuse_unsupported_options(options, plan.architecture);
        body   = render_plan_json(plan);
        status = plan.fits ? kPlanFitsExitStatus : kPlanDoesNotFitExitStatus;
        if (plan.fits) {
            logger->info("plan: the model fits with these options");
        } else {
            logger->warn("plan: the model does not fit with these options: {}", plan.error);
        }
    } catch (const std::exception& error) {
        body = render_plan_error_json(error.what());
        logger->error("plan: no plan could be made: {}", error.what());
    }
    // Standard output by name ("-", or /dev/stdout, which a shell redirection would otherwise resolve to the regular
    // file behind it) is written as the stream it is (RX-1174).
    if (options.plan_path == "-" || options.plan_path == "/dev/stdout") {
        std::cout << body << std::flush;
        if (!std::cout) {
            logger->error("plan: cannot write standard output");
            return kPlanFailedExitStatus;
        }
        return status;
    }
    // A regular file (or one not yet there) is written whole beside the report and renamed over it, so a failed write
    // leaves the previous report in place; a pipe or device is written directly. The staging name is this run's own:
    // two plans of one file never write, publish or remove each other's (RX-1163).
    std::error_code status_error;
    const std::filesystem::file_status target = std::filesystem::status(options.plan_path, status_error);
    const bool replace_file = std::filesystem::is_regular_file(target) || std::filesystem::status_known(target) == false ||
                              target.type() == std::filesystem::file_type::not_found;
    std::filesystem::path staging = options.plan_path;
    if (replace_file) {
        std::random_device entropy;
        const std::uint64_t unique = (static_cast<std::uint64_t>(entropy()) << 32U) ^ entropy() ^
                                     static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), ".%016llx.tmp", static_cast<unsigned long long>(unique));
        staging += suffix;
    }
    bool written = false;
    {
        std::ofstream file(replace_file ? staging : options.plan_path, std::ios::binary | std::ios::trunc);
        file << body;
        file.flush();
        file.close();
        written = static_cast<bool>(file) && !file.fail();
    }
    std::error_code rename_error;
    if (written && replace_file) { std::filesystem::rename(staging, options.plan_path, rename_error); }
    if (!written || rename_error) {
        if (replace_file) {
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
        }
        logger->error("plan: cannot write {}", options.plan_path.string());
        return kPlanFailedExitStatus;
    }
    return status;
}

} // namespace

int main(int argc, char** argv) {
    infernix::serve::ServeOptions options;
    try {
        options = infernix::serve::parse_serve_options(argc, argv, &infernix::Engine::artifact_architecture);
    } catch (const std::invalid_argument& exception) {
        std::cerr << "infernix-serve: " << exception.what() << '\n';
        std::cerr << infernix::serve::serve_usage_text(argv[0]);
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "infernix-serve: " << exception.what() << '\n';
        return 1;
    }
    if (options.help_requested) {
        std::cout << infernix::serve::serve_usage_text(argv[0]);
        return 0;
    }
    if (options.option_table_requested) {
        std::cout << infernix::option_table_json() << '\n';
        return 0;
    }
    options.build_identity = binary_identity(argv[0]);
    if (!options.context_cache.hybrid.persistent_file.empty()) {
        options.context_cache.hybrid.persistent_identity = options.build_identity;
    }
    install_stop_handlers();
    // Token/level colouring is opt-in (--log-colours on); the default keeps the log plain.
    infernix::serve::set_operational_log_colours(options.log_colours);

    infernix::product::LoggingOptions logging_options;
    logging_options.logger_name  = "infernix-serve";
    logging_options.level        = options.log_level;
    logging_options.presentation = infernix::product::LogPresentation::Service;
    logging_options.color        = options.log_colours ? infernix::product::LogColorMode::Always
                                                       : infernix::product::LogColorMode::Never;
    logging_options.log_file     = options.log_file;
    // A stderr that stops taking output (a selection in a legacy console, a pipe nobody reads)
    // must not stall the Engine's or the HTTP threads that log.
    logging_options.console_queue_bytes = infernix::product::kServeConsoleQueueBytes;
    infernix::product::LoggingRuntime logging(logging_options);
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
    infernix::product::StartupLogRenderer startup_log(logging);
    infernix::serve::OperationalLog operational_log(logger);
    if (!options.plan_path.empty()) { return run_plan(options, logger); }
    // Stop prompts use the transient bottom line beneath the statistics panel; output without one
    // (redirected, or not a terminal) logs them instead.
    const std::shared_ptr<infernix::product::TerminalProgress> console_line =
        logging.terminal_progress();
    // Shares its state with the Engine's copy of the options, and outlives the Engine.
    const infernix::PrefixCacheSaveControl save_control =
        options.context_cache.hybrid.persistent_save;
    // A scoring start has no prefix cache, so a cache file it was given is never saved (RX-1170).
    StopControl stop_control(
        !options.causal_scoring && !options.context_cache.hybrid.persistent_file.empty(),
        {.show =
             [&](const infernix::serve::StopConsoleLine& line) {
                 if (console_line->enabled()) {
                     if (line.text.empty()) {
                         console_line->clear();
                     } else {
                         console_line->update(line.text);
                     }
                 } else if (line.prompt) {
                     operational_log.write({.severity = infernix::serve::OperationalSeverity::Warning,
                                            .message  = line.text});
                 }
             },
         .record =
             [&](const infernix::serve::OperationalRecord& record) { operational_log.write(record); },
         // The writer checks between slabs of a few MiB, so it lets go within milliseconds unless
         // the disk stalls.
         .abandon_save = [save_control] { return save_control.abandon(std::chrono::seconds(2)); },
         .exit_now =
             [&] {
                 logging.flush();
                 std::_Exit(130);
             }});
    const StopEvents stop_events(stop_control);
#ifdef _WIN32
    const SessionEndStop session_end(!options.causal_scoring &&
                                     !options.context_cache.hybrid.persistent_file.empty());
#endif
    bool serving = false;

    try {
        infernix::serve::HttpServer server(options, logger, logging.terminal_panel());
        if (!server.bind()) {
            const int error = infernix::serve::probe_bind_error(options.host, options.port);
            operational_log.bind_failure(options.host, options.port, infernix::serve::bind_failure_reason(error));
            return 1;
        }

#if defined(INFERNIX_BUILD_ID) && defined(INFERNIX_CUDA_COMPILER_VERSION)
        logger->info("build {} (CUDA {})", INFERNIX_BUILD_ID, INFERNIX_CUDA_COMPILER_VERSION);
#elif defined(INFERNIX_BUILD_ID)
        logger->info("build {}", INFERNIX_BUILD_ID);
#endif
        if (options.config_path) {
            logger->info("{}", infernix::product::describe_config(*options.config_path, options.config_arguments));
        }
        // Refused from the artifact's directory before the model loads, so a bad option is reported as itself rather
        // than after (or hidden by) the load (RX-1144).
        infernix::serve::refuse_unsupported_options(options,
                                                    options.artifact_architecture);
        infernix::serve::GenerationService service(
            options, startup_log.observer(), infernix::product::engine_diagnostic_observer(logger));
        startup_log.engine_ready(service.load_summary());
        if (options.context_cache.ssd_capacity_bytes != 0 && !options.causal_scoring) {
            // The SSD tier (hybrid-prefix-cache-spec §5.7): a scratch file removed at exit, or, with a prefix cache
            // file, the file kept beside it across restarts (RX-1181). A scoring start builds no tier.
            const bool kept = !options.context_cache.hybrid.persistent_file.empty();
            logger->info("prefix cache SSD tier | {} GiB in {} | written when the Host tier fills, {}",
                         options.context_cache.ssd_capacity_bytes >> 30U, options.context_cache.ssd_directory.string(),
                         kept ? "kept at exit beside --prefix-cache-file" : "removed at exit");
        }
        operational_log.engine_capacity(service);
        startup_log.chat_template_roles(service.chat_template_role_support(),
                                        options.chat_template_path.string());

        using Clock                            = std::chrono::steady_clock;
        const Clock::time_point warmup_started = Clock::now();
        operational_log.warmup_started();
        try {
            service.warmup();
        } catch (const std::exception& exception) {
            const double seconds =
                std::chrono::duration<double>(Clock::now() - warmup_started).count();
            operational_log.warmup_failure(seconds, exception.what());
            return 1;
        }
        operational_log.warmup_complete(
            std::chrono::duration<double>(Clock::now() - warmup_started).count());
        server.attach(service);
        const ServingScope serving_scope(stop_control, server);
        infernix::serve::LauncherHandoff handoff;
        if (options.api_key.empty() &&
            !handoff.offer(server.instance_id(), options.port, argc, argv, options.artifact_path, options.log_file,
                           [] { StopEvents::dispatch(StopEvent::Terminate); })) {
            logger->warn("local launcher takeover is unavailable for this server");
        }

        serving = true;
        operational_log.server_ready(options.host, options.port, server.public_model_id(),
                                     !options.api_key.empty());

        const bool ok = server.listen();
#ifdef _WIN32
        // No requests remain. Under CPU saturation the repeated handoffs between the teardown
        // thread and CUDA driver threads can take longer than the launcher's stop deadline.
        // Give both sides a turn ahead of normal background work for the rest of this process.
        // Respect non-default priority classes and keep cleanup best-effort if Windows refuses.
        if (GetPriorityClass(GetCurrentProcess()) == NORMAL_PRIORITY_CLASS) {
            (void)SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
        }
#endif
        if (!ok) {
            operational_log.listen_failure(options.host, options.port);
            return 1;
        }
        if (server.engine_failed()) {
            operational_log.engine_failure_exit(infernix::serve::kEngineFailureExitStatus);
            return infernix::serve::kEngineFailureExitStatus;
        }
        operational_log.server_stopped();
        return 0;
    } catch (const std::exception& exception) {
        operational_log.server_failure(serving, exception.what());
        return 1;
    }
}
