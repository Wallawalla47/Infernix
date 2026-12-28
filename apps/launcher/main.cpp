// infernix-launcher: the web UI and the model-switching OpenAI/Anthropic endpoint in front of
// infernix-serve (docs/launcher.md).

#include "infernix_build_id.h"
#include "launcher/launcher.h"
#include "launcher/store.h"
#include "launcher/updates.h"
#include "launcher/util.h"
#include "serve/session_end.h"

#include <curl/curl.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <csignal>
#include <pthread.h>
#endif

namespace {

using infernix::launcher::Launcher;
using infernix::launcher::LauncherOptions;

// The launcher the stop handlers (the console control handler, the POSIX signal thread) act on, null outside main's
// hold of it. The mutex is held while a handler stops it and while main lets it go, so a handler never uses a launcher
// main has destroyed; the mutex itself is never destroyed, so a signal during static destruction still finds it.
std::mutex& launcher_mutex() {
    static auto* mutex = new std::mutex;
    return *mutex;
}
Launcher* g_launcher = nullptr; // launcher_mutex()

void set_launcher(Launcher* launcher) {
    std::lock_guard lock(launcher_mutex());
    g_launcher = launcher;
}

void stop_launcher() {
    std::lock_guard lock(launcher_mutex());
    if (g_launcher == nullptr) { return; }
    // Through the console's own thread: a console that takes no output (text selected in it) does not hold up the stop.
    g_launcher->print_console("stopping: the loaded model is stopped in order (it saves its caches)...");
    g_launcher->stop();
}

void print_usage(const char* program) {
    std::printf(
        "usage: %s [options]\n\n"
        "Starts the Infernix Launcher: a web UI to download, configure and run models, and one\n"
        "OpenAI- and Anthropic-compatible endpoint that loads whichever model a request names.\n\n"
        "  --host H          listen address (default: settings, 127.0.0.1)\n"
        "  --port N          listen port (default: settings, 1234)\n"
        "  --take-over N     manage a running local infernix-serve on port N instead of\n"
        "                    autoloading a model. Unload and launcher exit stop it.\n"
        "  --data-dir DIR    the folder of infernix-launcher.json (settings, model\n"
        "                    configurations, downloads) and, unless Settings name another,\n"
        "                    the logs (default: the launcher's own folder, else\n"
        "                    %s when that is read-only)\n"
        "  --serve FILE      the infernix-serve executable (default: beside the launcher)\n"
        "  --no-browser      do not open the web UI in a browser\n"
        "  --ui-dir DIR      serve the web UI from DIR instead of the built-in copy (development)\n"
        "  --version         print the build and exit\n"
        "  --help, -h        show this help and exit\n",
        program, infernix::launcher::path_utf8(infernix::launcher::user_data_dir()).c_str());
}

#ifdef _WIN32
BOOL WINAPI on_console_event(DWORD event) {
    switch (event) {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
    case CTRL_CLOSE_EVENT:
    case CTRL_LOGOFF_EVENT:
    case CTRL_SHUTDOWN_EVENT:
        stop_launcher();
        return TRUE;
    default: return FALSE;
    }
}
#endif

} // namespace

int main(int raw_argc, char** raw_argv) {
    // The arguments as UTF-8: on Windows the narrow argv is in the ANSI code page, which turns a folder named with other
    // letters into something else.
    std::vector<std::string> arguments;
#ifdef _WIN32
    (void)raw_argc;
    (void)raw_argv;
    {
        int count         = 0;
        wchar_t** wide    = CommandLineToArgvW(GetCommandLineW(), &count);
        for (int i = 0; wide != nullptr && i < count; ++i) { arguments.push_back(infernix::launcher::path_utf8(std::filesystem::path(wide[i]))); }
        if (wide != nullptr) { LocalFree(wide); }
    }
#else
    for (int i = 0; i < raw_argc; ++i) { arguments.emplace_back(raw_argv[i]); }
#endif
    if (arguments.empty()) { arguments.emplace_back("infernix-launcher"); }
    const int argc = static_cast<int>(arguments.size());
    const auto argv = [&arguments](int index) -> const std::string& { return arguments[static_cast<std::size_t>(index)]; };
    LauncherOptions options;
    options.version = INFERNIX_BUILD_ID;
    std::optional<std::filesystem::path> data_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv(i);
        const auto value      = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "infernix-launcher: %s needs a value\n", arg.c_str());
                std::exit(1);
            }
            return argv(++i);
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv(0).c_str());
            return 0;
        }
        if (arg == "--version") {
            std::printf("infernix-launcher %s\n", INFERNIX_BUILD_ID);
            return 0;
        }
        if (arg == "--host") {
            options.host = value();
        } else if (arg == "--port" || arg == "--take-over") {
            const std::string text = value();
            try {
                // The whole token: "80x" or "8 0" is a mistake, not port 80.
                std::size_t used = 0;
                const int port   = std::stoi(text, &used);
                if (used != text.size() || text.find_first_not_of("0123456789") != std::string::npos || port < 1 ||
                    port > 65535) {
                    throw std::out_of_range("port");
                }
                (arg == "--port" ? options.port : options.takeover_port) = port;
            } catch (const std::exception&) {
                std::fprintf(stderr, "infernix-launcher: %s takes 1-65535, not %s\n", arg.c_str(), text.c_str());
                return 1;
            }
        } else if (arg == "--data-dir") {
            // Absolute: the server runs in the data folder, so a relative path would mean another place.
            data_dir = std::filesystem::absolute(infernix::launcher::utf8_path(value()));
        } else if (arg == "--serve") {
            options.serve_executable = std::filesystem::absolute(infernix::launcher::utf8_path(value()));
        } else if (arg == "--ui-dir") {
            options.ui_dir = std::filesystem::absolute(infernix::launcher::utf8_path(value()));
        } else if (arg == "--no-browser") {
            options.open_browser = false;
        } else {
            std::fprintf(stderr, "infernix-launcher: unknown option %s (see --help)\n", arg.c_str());
            return 1;
        }
    }
    options.restart_args = infernix::launcher::restart_arguments({arguments.begin() + 1, arguments.end()});

    bool data_fallback = false;
    if (data_dir) {
        options.data_dir = *data_dir;
    } else {
        const infernix::launcher::DataDirChoice choice = infernix::launcher::choose_data_dir();
        options.data_dir                                = choice.dir;
        data_fallback                                   = choice.fallback;
    }

#ifdef _WIN32
    // The managed server shares this console so an orderly stop (CTRL_BREAK) can reach it; started
    // without one (a console without a window is one), the launcher makes a hidden one.
    if (GetConsoleCP() == 0 && AllocConsole()) { ShowWindow(GetConsoleWindow(), SW_HIDE); }
    SetConsoleOutputCP(CP_UTF8);
    // Inherited by the server: a crash ends it at once instead of waiting on Windows' error
    // dialog, so the watchdog sees the crash.
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#else
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    // A closed terminal stops the launcher in order, unless it was started to outlive one (nohup): a blocked signal
    // that is ignored still reaches sigwait, so it is not blocked then.
    struct sigaction hangup {};
    if (sigaction(SIGHUP, nullptr, &hangup) != 0 || hangup.sa_handler != SIG_IGN) { sigaddset(&signals, SIGHUP); }
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
#endif
    curl_global_init(CURL_GLOBAL_DEFAULT);

    int status = 0;
    {
        std::unique_ptr<Launcher> launcher;
        options.port_wait = std::chrono::seconds(4);
        try {
            launcher = std::make_unique<Launcher>(options);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "infernix-launcher: %s\n", error.what());
            curl_global_cleanup();
            return 1;
        }
        std::string error;
        if (!launcher->bind(error)) {
            std::fprintf(stderr, "infernix-launcher: %s\n", error.c_str());
            launcher->stop();
            curl_global_cleanup();
            return 1;
        }
        set_launcher(launcher.get());
#ifdef _WIN32
        SetConsoleCtrlHandler(on_console_event, TRUE);
        // A sign-out or a shutdown: this program has loaded user32.dll, so its console handler is not told of them.
        // It is ended before infernix-serve, which it stops in order.
        const infernix::serve::SessionEndWindow session_end(
            stop_launcher, [&launcher] { return launcher->keeps_prefix_cache(); },
            {.title = L"Infernix Launcher", .level = 0x300});
#else
        // Left blocked in sigwait when main returns first; it touches only launcher_mutex() and g_launcher.
        std::thread([signals] {
            int received = 0;
            sigwait(&signals, &received);
            stop_launcher();
        }).detach();
#endif
        const std::string url = launcher->ui_url();
        std::printf("Infernix Launcher %s\n", INFERNIX_BUILD_ID);
        std::printf("  Web UI     %s\n", url.c_str());
        std::printf("  OpenAI     %s/v1\n", url.c_str());
        std::printf("  Anthropic  %s\n", url.c_str());
        std::printf("  Settings   %s\n",
                    infernix::launcher::path_utf8(options.data_dir / infernix::launcher::Store::kMemoryFile).c_str());
        if (data_fallback) {
            std::printf("             (the launcher's own folder is read-only, so its settings are kept here)\n");
        }
        std::printf("  Event log  %s\n", launcher->event_log_file().c_str());
        std::printf("Press Ctrl+C to stop.\n\n");
        std::fflush(stdout);
        // A listener that failed by itself (not an explicit stop) is a failed run: a service manager restarts it.
        if (!launcher->serve()) { status = 1; }
        launcher->stop();
        set_launcher(nullptr); // waits for a handler still stopping it
    }
    curl_global_cleanup();
    return status;
}
