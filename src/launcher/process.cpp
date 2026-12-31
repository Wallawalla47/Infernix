#include "launcher/process.h"

#include "launcher/args.h"
#include "launcher/route_support.h"
#include "launcher/util.h"
#include "serve/launcher_handoff.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cwchar>
#include <cwctype>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#else
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <iterator>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <poll.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif
extern char** environ;
#endif

namespace infernix::launcher {

namespace {

// A variable's value for a child: where it names the variable itself (around_own_value), what the launcher's own
// environment holds, nothing when that has none.
std::string child_value(const std::string& name, const std::string& value) {
    const std::vector<std::string> parts = around_own_value(name, value);
    if (parts.size() == 1) { return value; }
    const std::string own = environment_variable(name).value_or(std::string());
    std::string out       = parts.front();
    for (std::size_t i = 1; i < parts.size(); ++i) { out += own + parts[i]; }
    return out;
}

} // namespace

std::optional<std::string> child_environment(const EnvOverlay& env, const std::string& name) {
    for (auto it = env.rbegin(); it != env.rend(); ++it) {
#ifdef _WIN32
        if (_stricmp(it->first.c_str(), name.c_str()) == 0) {
#else
        if (it->first == name) {
#endif
            return child_value(it->first, it->second);
        }
    }
    return environment_variable(name);
}

namespace {

// Set by a child's reader thread once its output pipe reached the end.
struct OutputEnd {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;

    void finish() {
        {
            std::lock_guard lock(mutex);
            done = true;
        }
        cv.notify_all();
    }

    bool wait(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex);
        return cv.wait_for(lock, timeout, [this] { return done; });
    }
};

} // namespace

#ifdef _WIN32

namespace {

std::wstring wide(std::string_view text) {
    if (text.empty()) { return {}; }
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring out(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size);
    return out;
}

std::string last_error_text() {
    const DWORD code = GetLastError();
    wchar_t* buffer  = nullptr;
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, code, 0, reinterpret_cast<LPWSTR>(&buffer), 0, nullptr);
    std::string text = buffer != nullptr ? path_utf8(std::filesystem::path(buffer)) : std::string{};
    if (buffer != nullptr) { LocalFree(buffer); }
    return trim(text) + " (" + std::to_string(code) + ")";
}

struct Handle {
    HANDLE value = nullptr;
    Handle() = default;
    explicit Handle(HANDLE h) : value(h) {}
    Handle(const Handle&)            = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    void reset(HANDLE h = nullptr) {
        if (value != nullptr && value != INVALID_HANDLE_VALUE) { CloseHandle(value); }
        value = h;
    }
    HANDLE release() {
        HANDLE h = value;
        value    = nullptr;
        return h;
    }
};

} // namespace

struct ChildProcess::Impl {
    HANDLE process = nullptr;
    Handle claim;
    Handle stop;
    HANDLE job     = nullptr;
    HANDLE pipe    = nullptr;
    DWORD pid      = 0;
    std::thread reader;
    std::shared_ptr<OutputEnd> output_end = std::make_shared<OutputEnd>();

    ~Impl() {
        if (!claim.value && process != nullptr && WaitForSingleObject(process, 0) == WAIT_TIMEOUT) {
            TerminateProcess(process, 1);
            WaitForSingleObject(process, 5000);
        }
        // The job first (kill on close): a process the server started that still holds the output pipe ends with it,
        // so the reader sees the pipe's end even when the one cancel below lands between two of its reads.
        if (job != nullptr) { CloseHandle(job); }
        if (pipe != nullptr) { CancelIoEx(pipe, nullptr); }
        if (reader.joinable()) { reader.join(); }
        if (pipe != nullptr) { CloseHandle(pipe); }
        if (process != nullptr) { CloseHandle(process); }
    }
};

// The launcher's environment block with `env` on top (names compared without case, sorted as
// Windows keeps them; the per-drive "=C:" entries kept first). Empty when there is nothing to add.
std::wstring environment_block(const EnvOverlay& env) {
    if (env.empty()) { return {}; }
    std::vector<std::wstring> hidden;
    std::map<std::wstring, std::pair<std::wstring, std::wstring>> named; // folded name -> (name, value)
    const auto fold = [](std::wstring text) {
        for (wchar_t& c : text) { c = static_cast<wchar_t>(towupper(c)); }
        return text;
    };
    if (wchar_t* block = GetEnvironmentStringsW()) {
        for (const wchar_t* entry = block; *entry != L'\0'; entry += wcslen(entry) + 1) {
            const std::wstring text(entry);
            const std::size_t equals = text.find(L'=', 1);
            if (text.starts_with(L"=") || equals == std::wstring::npos) {
                hidden.push_back(text);
                continue;
            }
            named[fold(text.substr(0, equals))] = {text.substr(0, equals), text.substr(equals + 1)};
        }
        FreeEnvironmentStringsW(block);
    }
    for (const auto& [name, value] : env) { named[fold(wide(name))] = {wide(name), wide(child_value(name, value))}; }
    std::wstring out;
    for (const std::wstring& entry : hidden) { out += entry + L'\0'; }
    for (const auto& [folded, entry] : named) { out += entry.first + L'=' + entry.second + L'\0'; }
    out += L'\0';
    return out;
}

std::unique_ptr<ChildProcess> ChildProcess::start(const std::filesystem::path& executable,
                                                  const std::vector<std::string>& args,
                                                  const std::filesystem::path& working_dir,
                                                  OutputHandler on_output, const EnvOverlay& env) {
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read_raw = nullptr;
    HANDLE write_raw = nullptr;
    if (!CreatePipe(&read_raw, &write_raw, &inheritable, 1 << 16)) {
        throw std::runtime_error("cannot create a pipe: " + last_error_text());
    }
    Handle read_end(read_raw);
    Handle write_end(write_raw);
    SetHandleInformation(read_end.value, HANDLE_FLAG_INHERIT, 0);
    Handle null_input(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                                  OPEN_EXISTING, 0, nullptr));

    // Inherit only the pipe and NUL: never the launcher's listening socket or files.
    SIZE_T list_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &list_size);
    std::vector<std::byte> list_storage(list_size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(list_storage.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &list_size)) {
        throw std::runtime_error("cannot prepare process attributes: " + last_error_text());
    }
    std::array<HANDLE, 2> inherited = {write_end.value, null_input.value};
    UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited.data(),
                              sizeof(HANDLE) * inherited.size(), nullptr, nullptr);

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb         = sizeof(startup);
    startup.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput  = null_input.value;
    startup.StartupInfo.hStdOutput = write_end.value;
    startup.StartupInfo.hStdError  = write_end.value;
    startup.lpAttributeList        = list;

    std::wstring command_wide = wide(windows_command_line(path_utf8(executable), args));
    const std::wstring directory = working_dir.wstring();

    // The launcher's console is shared, with or without a window (a program may start the launcher on
    // a console that has none), so CTRL_BREAK_EVENT can reach the child's own group. Only a launcher
    // with no console at all gives the child a hidden console of its own.
    DWORD flags = CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT |
                  CREATE_SUSPENDED;
    if (GetConsoleCP() == 0) { flags |= CREATE_NO_WINDOW; }
    std::wstring environment = environment_block(env);
    PROCESS_INFORMATION info{};
    const BOOL created = CreateProcessW(executable.wstring().c_str(), command_wide.data(), nullptr, nullptr,
                                        TRUE, flags, environment.empty() ? nullptr : environment.data(),
                                        directory.empty() ? nullptr : directory.c_str(), &startup.StartupInfo, &info);
    DeleteProcThreadAttributeList(list);
    if (!created) {
        throw std::runtime_error("cannot start " + path_utf8(executable) + ": " + last_error_text());
    }
    write_end.reset();
    null_input.reset();

    auto impl     = std::make_unique<Impl>();
    impl->process = info.hProcess;
    impl->pid     = info.dwProcessId;
    // The job ends the child with the launcher, however the launcher ends. A child it cannot hold
    // is not started: it would outlive a crashed launcher, keeping the GPU and its port.
    impl->job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (impl->job == nullptr ||
        !SetInformationJobObject(impl->job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) ||
        !AssignProcessToJobObject(impl->job, info.hProcess)) {
        const std::string reason = last_error_text();
        CloseHandle(info.hThread); // impl ends the suspended process
        throw std::runtime_error("cannot tie " + path_utf8(executable) + " to the launcher (a job object): " + reason);
    }
    if (ResumeThread(info.hThread) == static_cast<DWORD>(-1)) {
        const std::string reason = last_error_text();
        CloseHandle(info.hThread); // impl ends the process that never ran
        throw std::runtime_error("cannot start " + path_utf8(executable) + ": its main thread would not resume: " + reason);
    }
    CloseHandle(info.hThread);
    impl->pipe   = read_end.release();
    HANDLE pipe  = impl->pipe;
    impl->reader = std::thread([pipe, end = impl->output_end, on_output = std::move(on_output)] {
        std::array<char, 1 << 16> buffer{};
        for (;;) {
            DWORD got = 0;
            if (!ReadFile(pipe, buffer.data(), static_cast<DWORD>(buffer.size()), &got, nullptr) || got == 0) {
                break;
            }
            if (on_output) { on_output(std::string_view(buffer.data(), got)); }
        }
        end->finish();
    });
    return std::unique_ptr<ChildProcess>(new ChildProcess(std::move(impl)));
}

std::uint32_t ChildProcess::pid() const noexcept { return impl_->pid; }

std::optional<int> ChildProcess::exit_code() {
    if (WaitForSingleObject(impl_->process, 0) != WAIT_OBJECT_0) { return std::nullopt; }
    DWORD code = 0;
    GetExitCodeProcess(impl_->process, &code);
    return static_cast<int>(code);
}

bool ChildProcess::wait_for(std::chrono::milliseconds timeout) {
    return WaitForSingleObject(impl_->process, static_cast<DWORD>(timeout.count())) == WAIT_OBJECT_0;
}

bool ChildProcess::wait_output(std::chrono::milliseconds timeout) { return impl_->output_end->wait(timeout); }

bool ChildProcess::request_stop() {
    if (impl_->stop.value) { return SetEvent(impl_->stop.value) != 0; }
    return GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, impl_->pid) != 0;
}

void ChildProcess::kill() { TerminateProcess(impl_->process, 1); }

std::optional<ProcessUsage> ChildProcess::usage() const {
    PROCESS_MEMORY_COUNTERS_EX memory{};
    if (!GetProcessMemoryInfo(impl_->process, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),
                              sizeof(memory))) {
        return std::nullopt;
    }
    ProcessUsage usage;
    usage.working_set   = memory.WorkingSetSize;
    usage.private_bytes = memory.PrivateUsage;
    FILETIME created{}, exited{}, kernel{}, user{};
    if (GetProcessTimes(impl_->process, &created, &exited, &kernel, &user)) {
        const auto ticks = [](const FILETIME& t) {
            return (static_cast<std::uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
        };
        usage.cpu_seconds = static_cast<double>(ticks(kernel) + ticks(user)) / 1e7;
    }
    return usage;
}

bool open_in_browser(const std::string& url) {
    // ShellExecute answers a value above 32 when it started the handler.
    return reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", wide(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL)) > 32;
}

bool spawn_detached(const std::filesystem::path& executable, const std::vector<std::string>& args) {
    return spawn_detached_command_line(executable, windows_command_line(path_utf8(executable), args));
}

bool spawn_detached_command_line(const std::filesystem::path& executable, const std::string& command_line) {
    const std::wstring command_wide = wide(command_line);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION info{};
    // Out of any job the launcher runs in, so it outlives the launcher; a job that forbids that
    // gets a plain detached process.
    for (const DWORD extra : {static_cast<DWORD>(CREATE_BREAKAWAY_FROM_JOB), DWORD{0}}) {
        std::wstring line = command_wide;
        if (CreateProcessW(executable.wstring().c_str(), line.data(), nullptr, nullptr, FALSE,
                           CREATE_NEW_PROCESS_GROUP | CREATE_NEW_CONSOLE | extra, nullptr, nullptr, &startup, &info)) {
            CloseHandle(info.hThread);
            CloseHandle(info.hProcess);
            return true;
        }
    }
    return false;
}

#else // POSIX

namespace {

// The launcher blocks SIGINT/SIGTERM/SIGHUP (a sigwait thread takes them) and ignores SIGPIPE;
// a child must not inherit either, or SIGTERM could never stop it.
void init_spawn_attributes(posix_spawnattr_t& attributes, bool own_group) {
    posix_spawnattr_init(&attributes);
    sigset_t none;
    sigemptyset(&none);
    posix_spawnattr_setsigmask(&attributes, &none);
    sigset_t defaults;
    sigemptyset(&defaults);
    for (const int signal : {SIGINT, SIGTERM, SIGHUP, SIGPIPE}) { sigaddset(&defaults, signal); }
    posix_spawnattr_setsigdefault(&attributes, &defaults);
    short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF;
    if (own_group) {
        flags |= POSIX_SPAWN_SETPGROUP;
        posix_spawnattr_setpgroup(&attributes, 0);
    }
    posix_spawnattr_setflags(&attributes, flags);
}

// A server must not outlive the launcher (Windows: the job object). Linux's PR_SET_PDEATHSIG kills a child when
// the thread that forked it ends, not the process, so every ChildProcess is forked by this one thread, which lives
// as long as the launcher: it is never joined and its state never destroyed. A launcher that dies, even by
// SIGKILL, takes its servers with it; one started from a short-lived HTTP worker thread is not ended with it.
class Spawner {
public:
    static Spawner& instance() {
        static Spawner* const spawner = new Spawner();
        return *spawner;
    }

    // Runs `fork_child` (a pid, or -errno) on the spawner thread and returns its result.
    pid_t run(const std::function<pid_t()>& fork_child) {
        std::packaged_task<pid_t()> task(fork_child);
        std::future<pid_t> result = task.get_future();
        {
            std::lock_guard lock(mutex_);
            tasks_.push_back(std::move(task));
        }
        cv_.notify_one();
        return result.get();
    }

private:
    Spawner() {
        std::thread([this] {
            // The launcher's sigwait thread takes SIGINT/SIGTERM/SIGHUP; this thread must never receive them.
            sigset_t all;
            sigfillset(&all);
            pthread_sigmask(SIG_BLOCK, &all, nullptr);
            for (;;) {
                std::packaged_task<pid_t()> task;
                {
                    std::unique_lock lock(mutex_);
                    cv_.wait(lock, [this] { return !tasks_.empty(); });
                    task = std::move(tasks_.front());
                    tasks_.pop_front();
                }
                task();
            }
        }).detach();
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<pid_t()>> tasks_;
};

// Forks and execs a ChildProcess on the spawner thread: stdin from /dev/null, stdout and stderr into `output`,
// its own process group, the signal mask and the dispositions the launcher changed reset (it blocks
// SIGINT/SIGTERM/SIGHUP for its sigwait thread and ignores SIGPIPE; a child inheriting either could not be
// stopped with SIGTERM), and on Linux SIGKILL once the spawner thread, so the launcher, ends. The pid, or -errno
// of the step that failed.
pid_t fork_child(const char* path, char* const* argv, char* const* envp, const char* working_dir, int output) {
    int status[2];
    if (::pipe2(status, O_CLOEXEC) != 0) { return -errno; }
    const pid_t parent = ::getpid();
    const pid_t pid    = ::fork();
    if (pid < 0) {
        const int error = errno;
        ::close(status[0]);
        ::close(status[1]);
        return -error;
    }
    if (pid == 0) {
        // The child: async-signal-safe calls only until exec.
        const auto fail = [&] {
            const int error = errno;
            (void)!::write(status[1], &error, sizeof(error));
            ::_exit(127);
        };
        (void)::setpgid(0, 0);
#ifdef __linux__
        if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) { fail(); }
        if (::getppid() != parent) { ::_exit(127); } // the launcher ended before the line above took effect
#else
        (void)parent;
#endif
        struct sigaction defaults {};
        defaults.sa_handler = SIG_DFL;
        sigemptyset(&defaults.sa_mask);
        for (const int signal : {SIGINT, SIGTERM, SIGHUP, SIGPIPE}) { (void)::sigaction(signal, &defaults, nullptr); }
        sigset_t none;
        sigemptyset(&none);
        (void)::sigprocmask(SIG_SETMASK, &none, nullptr);
        // The pipe may sit on descriptor 1 or 2 when the launcher's own standard streams are closed: dup2 onto itself
        // keeps its close-on-exec flag, so it is first moved above them.
        int out = output;
        if (out <= 2) { out = ::fcntl(out, F_DUPFD, 3); }
        const int input = ::open("/dev/null", O_RDONLY);
        if (out < 0 || input < 0 || ::dup2(input, 0) < 0 || ::dup2(out, 1) < 0 || ::dup2(out, 2) < 0) { fail(); }
        if (input > 2) { ::close(input); }
        if (out != output && out > 2) { ::close(out); }
        if (working_dir != nullptr && ::chdir(working_dir) != 0) { fail(); }
        ::execve(path, argv, envp);
        fail();
    }
    (void)::setpgid(pid, pid); // the child does it too: whichever runs first, `kill(-pid)` finds the group
    ::close(status[1]);
    int child_error = 0;
    ssize_t got     = 0;
    do {
        got = ::read(status[0], &child_error, sizeof(child_error));
    } while (got < 0 && errno == EINTR);
    ::close(status[0]);
    if (got == static_cast<ssize_t>(sizeof(child_error))) {
        int raw = 0;
        (void)::waitpid(pid, &raw, 0);
        return -child_error;
    }
    return pid; // the status pipe closed on exec
}

} // namespace

struct ChildProcess::Impl {
    pid_t pid = -1;
    int pidfd = -1;
    int claim = -1;
    int pipe  = -1;
    std::thread reader;
    std::shared_ptr<OutputEnd> output_end = std::make_shared<OutputEnd>();
    std::mutex mutex;
    std::optional<int> status;

    std::optional<int> poll() {
        std::lock_guard lock(mutex);
        if (status) { return status; }
#ifdef __linux__
        if (pidfd >= 0) {
            // A non-parent can observe exit but cannot reap the process or read its exit status.
            pollfd descriptor{pidfd, POLLIN, 0};
            if (::poll(&descriptor, 1, 0) > 0) { status = -1; }
            return status;
        }
#endif
        int raw = 0;
        if (waitpid(pid, &raw, WNOHANG) == pid) {
            status = WIFEXITED(raw) ? WEXITSTATUS(raw) : 128 + WTERMSIG(raw);
        }
        return status;
    }

    ~Impl() {
        if (claim >= 0) { close(claim); }
        if (pidfd >= 0) {
            close(pidfd);
            return;
        }
        if (pid <= 0) { return; }
        if (!poll()) {
            ::kill(-pid, SIGKILL);
            int raw = 0;
            waitpid(pid, &raw, 0);
        }
        if (reader.joinable()) { reader.join(); }
        if (pipe >= 0) { close(pipe); }
    }
};

// The launcher's environment with `env` on top, as "NAME=value" strings (empty: use `environ`).
std::vector<std::string> environment_strings(const EnvOverlay& env) {
    std::vector<std::string> out;
    if (env.empty()) { return out; }
    for (char** entry = environ; *entry != nullptr; ++entry) {
        const std::string text(*entry);
        const std::string name = text.substr(0, text.find('='));
        const bool replaced    = std::any_of(env.begin(), env.end(), [&](const auto& pair) { return pair.first == name; });
        if (!replaced) { out.push_back(text); }
    }
    for (auto it = env.begin(); it != env.end(); ++it) {
        if (std::none_of(it + 1, env.end(), [&](const auto& later) { return later.first == it->first; })) {
            out.push_back(it->first + "=" + child_value(it->first, it->second));
        }
    }
    return out;
}

std::unique_ptr<ChildProcess> ChildProcess::start(const std::filesystem::path& executable,
                                                  const std::vector<std::string>& args,
                                                  const std::filesystem::path& working_dir,
                                                  OutputHandler on_output, const EnvOverlay& env) {
    // Both ends close on exec, so a child started at the same time (a --help probe) cannot hold
    // this pipe open; dup2 into the child's 1 and 2 clears the flag there.
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) { throw std::runtime_error("cannot create a pipe"); }

    std::vector<std::string> argv_storage;
    argv_storage.push_back(executable.string());
    argv_storage.insert(argv_storage.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& arg : argv_storage) { argv.push_back(arg.data()); }
    argv.push_back(nullptr);
    std::vector<std::string> env_storage = environment_strings(env);
    std::vector<char*> envp;
    for (std::string& entry : env_storage) { envp.push_back(entry.data()); }
    envp.push_back(nullptr);
    const std::string path = executable.string();
    const std::string directory = working_dir.string();
    const pid_t pid = Spawner::instance().run([&] {
        return fork_child(path.c_str(), argv.data(), env_storage.empty() ? environ : envp.data(),
                          directory.empty() ? nullptr : directory.c_str(), fds[1]);
    });
    close(fds[1]);
    if (pid < 0) {
        close(fds[0]);
        throw std::runtime_error("cannot start " + executable.string() + ": " + std::strerror(-pid));
    }
    auto impl  = std::make_unique<Impl>();
    impl->pid  = pid;
    impl->pipe = fds[0];
    const int pipe_fd = fds[0];
    impl->reader = std::thread([pipe_fd, end = impl->output_end, on_output = std::move(on_output)] {
        std::array<char, 1 << 16> buffer{};
        for (;;) {
            const ssize_t got = read(pipe_fd, buffer.data(), buffer.size());
            if (got < 0 && errno == EINTR) { continue; }
            if (got <= 0) { break; }
            if (on_output) { on_output(std::string_view(buffer.data(), static_cast<std::size_t>(got))); }
        }
        end->finish();
    });
    return std::unique_ptr<ChildProcess>(new ChildProcess(std::move(impl)));
}

std::uint32_t ChildProcess::pid() const noexcept { return static_cast<std::uint32_t>(impl_->pid); }

std::optional<int> ChildProcess::exit_code() { return impl_->poll(); }

bool ChildProcess::wait_output(std::chrono::milliseconds timeout) { return impl_->output_end->wait(timeout); }

bool ChildProcess::wait_for(std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        if (impl_->poll()) { return true; }
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

bool ChildProcess::request_stop() {
#ifdef __linux__
    if (impl_->pidfd >= 0) { return syscall(SYS_pidfd_send_signal, impl_->pidfd, SIGTERM, nullptr, 0) == 0; }
#endif
    return ::kill(-impl_->pid, SIGTERM) == 0;
}

void ChildProcess::kill() {
#ifdef __linux__
    if (impl_->pidfd >= 0) {
        syscall(SYS_pidfd_send_signal, impl_->pidfd, SIGKILL, nullptr, 0);
        return;
    }
#endif
    ::kill(-impl_->pid, SIGKILL);
}

std::optional<ProcessUsage> ChildProcess::usage() const {
    std::ifstream status("/proc/" + std::to_string(impl_->pid) + "/status");
    if (!status) { return std::nullopt; }
    ProcessUsage usage;
    std::string line;
    while (std::getline(status, line)) {
        std::istringstream fields(line);
        std::string key;
        std::uint64_t kib = 0;
        fields >> key >> kib;
        if (key == "VmRSS:") { usage.working_set = kib * 1024; }
        if (key == "RssAnon:") { usage.private_bytes = kib * 1024; }
    }
    std::ifstream stat("/proc/" + std::to_string(impl_->pid) + "/stat");
    std::string text((std::istreambuf_iterator<char>(stat)), std::istreambuf_iterator<char>());
    const std::size_t close = text.rfind(')');
    if (close != std::string::npos) {
        std::istringstream fields(text.substr(close + 2));
        std::string field;
        std::uint64_t utime = 0, stime = 0;
        for (int index = 3; fields >> field; ++index) {
            if (index == 14) { utime = std::stoull(field); }
            if (index == 15) {
                stime = std::stoull(field);
                break;
            }
        }
        usage.cpu_seconds = static_cast<double>(utime + stime) / static_cast<double>(sysconf(_SC_CLK_TCK));
    }
    return usage;
}

bool open_in_browser(const std::string& url) {
#ifdef __APPLE__
    const char* opener = "open";
#else
    const char* opener = "xdg-open";
#endif
    std::string program = opener;
    std::string target  = url;
    char* argv[]        = {program.data(), target.data(), nullptr};
    pid_t pid           = -1;
    posix_spawnattr_t attributes;
    init_spawn_attributes(attributes, false);
    const int error = posix_spawnp(&pid, opener, nullptr, &attributes, argv, environ);
    posix_spawnattr_destroy(&attributes);
    if (error == 0) {
        std::thread([pid] {
            int status = 0;
            waitpid(pid, &status, 0);
        }).detach();
    }
    return error == 0;
}

bool spawn_detached(const std::filesystem::path& executable, const std::vector<std::string>& args) {
    std::vector<std::string> storage = {executable.string()};
    storage.insert(storage.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& arg : storage) { argv.push_back(arg.data()); }
    argv.push_back(nullptr);
    posix_spawnattr_t attributes;
    init_spawn_attributes(attributes, true);
    pid_t pid       = -1;
    const int error = posix_spawn(&pid, executable.c_str(), nullptr, &attributes, argv.data(), environ);
    posix_spawnattr_destroy(&attributes);
    if (error != 0) { return false; }
    std::thread([pid] {
        int status = 0;
        waitpid(pid, &status, 0);
    }).detach();
    return true;
}

#endif

#ifdef _WIN32
bool end_leftover_process(std::uint32_t pid, std::string_view file_name, std::uint64_t started,
                          std::chrono::milliseconds wait) {
    const HANDLE process = OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
    if (process == nullptr) { return true; } // gone, or another user's process (not one of ours)
    bool ended = WaitForSingleObject(process, 0) == WAIT_OBJECT_0;
    if (!ended) {
        // The id may have been given to another process since the marker was written: only the process created at
        // the recorded time is ours.
        FILETIME created{}, exited{}, kernel{}, user{};
        if (started == 0 || GetProcessTimes(process, &created, &exited, &kernel, &user) == 0 ||
            ((static_cast<std::uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime) != started) {
            CloseHandle(process);
            return true;
        }
        // A process already being ended (its parent's job object just closed) may not tell its image name: it is
        // not ended again, only waited for.
        std::wstring image(32768, L'\0');
        DWORD size = static_cast<DWORD>(image.size());
        if (QueryFullProcessImageNameW(process, 0, image.data(), &size) != 0) {
            image.resize(size);
            if (!iequals(path_utf8(std::filesystem::path(image).filename()), file_name)) {
                CloseHandle(process);
                return true; // the id was reused by another program
            }
            TerminateProcess(process, 1);
        }
        ended = WaitForSingleObject(process, static_cast<DWORD>(wait.count())) == WAIT_OBJECT_0;
    }
    CloseHandle(process);
    return ended;
}

std::optional<std::filesystem::path> find_program(std::string_view name) {
    std::wstring path(32768, L'\0');
    const DWORD length = GetEnvironmentVariableW(L"PATH", path.data(), static_cast<DWORD>(path.size()));
    if (length == 0 || length >= path.size()) { return std::nullopt; }
    path.resize(length);
    std::filesystem::path file = utf8_path(name);
    if (!file.has_extension()) { file += ".exe"; }
    for (std::size_t at = 0; at <= path.size();) {
        const std::size_t end = std::min(path.find(L';', at), path.size());
        std::wstring dir      = path.substr(at, end - at);
        at                    = end + 1;
        if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"') { dir = dir.substr(1, dir.size() - 2); }
        if (dir.empty()) { continue; }
        const std::filesystem::path candidate = std::filesystem::path(dir) / file;
        // Not std::filesystem::is_regular_file: an app execution alias (WindowsApps\python.exe) is a reparse point
        // that does not resolve to a file, yet starts its program.
        const DWORD attributes = GetFileAttributesW(candidate.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0) { return candidate; }
    }
    return std::nullopt;
}
#else
namespace {
// A process that ended and waits for its parent to collect its status ('Z' in /proc/<pid>/stat) holds nothing.
bool zombie(std::uint32_t pid) {
    std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
    std::string text((std::istreambuf_iterator<char>(stat)), std::istreambuf_iterator<char>());
    const std::size_t close = text.rfind(')');
    return close != std::string::npos && close + 2 < text.size() && text[close + 2] == 'Z';
}

// Field 22 of /proc/<pid>/stat (clock ticks after boot at which the process started); 0 when unreadable. The fields
// after the parenthesised command name start with the state (field 3), so field 22 is the 20th of them.
std::uint64_t start_stamp(std::uint32_t pid) {
    std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
    std::string text((std::istreambuf_iterator<char>(stat)), std::istreambuf_iterator<char>());
    const std::size_t close = text.rfind(')');
    if (close == std::string::npos) { return 0; }
    std::istringstream fields(text.substr(close + 1));
    std::string field;
    for (int index = 3; fields >> field; ++index) {
        if (index == 22) { return std::strtoull(field.c_str(), nullptr, 10); }
    }
    return 0;
}
} // namespace

bool end_leftover_process(std::uint32_t pid, std::string_view file_name, std::uint64_t started,
                          std::chrono::milliseconds wait) {
#ifdef __linux__
    std::error_code error;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/" + std::to_string(pid) + "/exe", error);
    if (error) { return true; } // gone, or another user's process
    std::string name = exe.filename().string();
    if (name.ends_with(" (deleted)")) { name.resize(name.size() - 10); }
    if (name != file_name) { return true; }
    if (started == 0 || start_stamp(pid) != started) { return true; } // the id now belongs to another process
    ::kill(static_cast<pid_t>(pid), SIGKILL);
    const auto deadline = std::chrono::steady_clock::now() + wait;
    for (;;) {
        if (::kill(static_cast<pid_t>(pid), 0) != 0 || zombie(pid)) { return true; }
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#else
    (void)pid;
    (void)file_name;
    (void)started;
    (void)wait;
    return true;
#endif
}

std::optional<std::filesystem::path> find_program(std::string_view name) {
    const char* path = std::getenv("PATH");
    if (path == nullptr) { return std::nullopt; }
    std::stringstream dirs(path);
    std::string dir;
    while (std::getline(dirs, dir, ':')) {
        if (dir.empty()) { continue; }
        const std::filesystem::path candidate = std::filesystem::path(dir) / std::string(name);
        if (::access(candidate.c_str(), X_OK) == 0 && !std::filesystem::is_directory(candidate)) { return candidate; }
    }
    return std::nullopt;
}
#endif

ChildProcess::ChildProcess(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ChildProcess::~ChildProcess() = default;

std::shared_ptr<ChildProcess> ChildProcess::claim(const std::string& id, int port,
                                                  const std::filesystem::path& configured, ServerInvocation& invocation) {
    const std::invalid_argument unavailable(
        "cannot take control of this server. Use a current standalone infernix-serve on this computer, "
        "or attach read-only. Servers started by another launcher cannot be taken over.");
    const std::invalid_argument busy("another launcher already controls this server");
    // Server instance ids are serve-PID-START (the stand-in uses fake-PID-START).
    const auto first = id.find('-');
    const auto last = id.rfind('-');
    int pid = 0;
    if (first == last || last + 1 == id.size() || id.size() > 80 ||
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != std::string::npos) { throw unavailable; }
    const auto parsed = std::from_chars(id.data() + first + 1, id.data() + last, pid);
    if (parsed.ec != std::errc{} || parsed.ptr != id.data() + last || pid <= 0) { throw unavailable; }
    auto impl = std::make_unique<Impl>();
    std::string text;
    std::error_code error;
    const std::string name = "infernix-" + id;
#ifdef _WIN32
    impl->claim.reset(CreateEventA(nullptr, TRUE, FALSE, (name + "-owner").c_str()));
    if (!impl->claim.value) { throw unavailable; }
    if (GetLastError() == ERROR_ALREADY_EXISTS) { throw busy; }
    impl->pid = static_cast<DWORD>(pid);
    impl->process = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, FALSE, impl->pid);
    if (!impl->process) { throw unavailable; }
    std::wstring path(32768, L'\0');
    DWORD count = static_cast<DWORD>(path.size());
    if (!QueryFullProcessImageNameW(impl->process, 0, path.data(), &count)) { throw unavailable; }
    path.resize(count);
    invocation.executable = path;
    Handle mapping(OpenFileMappingA(FILE_MAP_READ, FALSE, name.c_str()));
    impl->stop.reset(OpenEventA(EVENT_MODIFY_STATE, FALSE, (name + "-stop").c_str()));
    if (!mapping.value || !impl->stop.value) { throw unavailable; }
    text.resize(serve::kHandoffBytes);
    const void* view = MapViewOfFile(mapping.value, FILE_MAP_READ, 0, 0, text.size());
    if (!view) { throw unavailable; }
    std::memcpy(text.data(), view, text.size());
    UnmapViewOfFile(view);
    if (const auto end = text.find('\0'); end != std::string::npos) { text.resize(end); }
#elif defined(__linux__)
    // Pin before consulting /proc. If the process disappears during inspection the pinned
    // descriptor reports exit, and a replacement with the same pid can never receive a signal.
    impl->pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
    if (impl->pidfd < 0 || syscall(SYS_pidfd_send_signal, impl->pidfd, 0, nullptr, 0) != 0) { throw unavailable; }
    impl->pid = pid;
    const std::filesystem::path proc = "/proc/" + std::to_string(pid);
    invocation.executable = std::filesystem::read_symlink(proc / "exe", error);
    if (error) { throw unavailable; }
    const std::string target = "/memfd:" + name + " (deleted)";
    for (std::filesystem::directory_iterator it(proc / "fd", error), end; !error && it != end; it.increment(error)) {
        std::error_code ignored;
        if (std::filesystem::read_symlink(it->path(), ignored) != target) { continue; }
        impl->claim = ::open(it->path().c_str(), O_RDONLY | O_CLOEXEC);
        break;
    }
    if (impl->claim < 0) { throw unavailable; }
    if (::flock(impl->claim, LOCK_EX | LOCK_NB) != 0) { throw busy; }
    text.resize(serve::kHandoffBytes);
    const ssize_t size = ::read(impl->claim, text.data(), text.size());
    if (size <= 0) { throw unavailable; }
    text.resize(static_cast<std::size_t>(size));
#else
    throw unavailable;
#endif
    if (!std::filesystem::equivalent(invocation.executable, configured, error) &&
        !iequals(path_utf8(invocation.executable.stem()), "infernix-serve")) { throw unavailable; }
    try {
        const Json data = Json::parse(text);
        if (data.at("id") != id || data.at("port") != port) { throw unavailable; }
        invocation.working_dir = utf8_path(data.at("cwd").get<std::string>());
        invocation.artifact = invocation.working_dir / utf8_path(data.at("artifact").get<std::string>());
        invocation.args = data.at("args").get<std::vector<std::string>>();
        const auto log = data.at("log").get<std::string>();
        if (!log.empty()) { invocation.log_file = invocation.working_dir / utf8_path(log); }
    } catch (const Json::exception&) { throw unavailable; }
    impl->output_end->finish(); // the original console stays with the server
    auto process = std::shared_ptr<ChildProcess>(new ChildProcess(std::move(impl)));
    if (process->exit_code()) { throw unavailable; }
    return process;
}

std::optional<CaptureResult> run_capture(const std::filesystem::path& executable,
                                         const std::vector<std::string>& args, std::chrono::milliseconds timeout,
                                         const EnvOverlay& env, const std::filesystem::path& working_dir) {
    auto output = std::make_shared<std::string>();
    auto mutex  = std::make_shared<std::mutex>();
    std::unique_ptr<ChildProcess> child;
    try {
        child = ChildProcess::start(
            executable, args, working_dir.empty() ? executable.parent_path() : working_dir,
            [output, mutex](std::string_view chunk) {
                std::lock_guard lock(*mutex);
                output->append(chunk);
            },
            env);
    } catch (const std::exception&) { return std::nullopt; }
    if (!child->wait_for(timeout)) {
        child->kill();
        child.reset();
        return std::nullopt;
    }
    const int code = child->exit_code().value_or(-1);
    // The leader has ended: a helper it started that still holds the output pipe (a wrapper script's child) would keep
    // the reader waiting for end of output past the timeout. Its process group ends with it.
    child->kill();
    child.reset(); // joins the reader, so the output is complete
    std::lock_guard lock(*mutex);
    return CaptureResult{*output, code};
}

std::string plan_run_failure(const std::optional<CaptureResult>& run) {
    if (!run) { return "infernix-serve --plan did not finish"; }
    constexpr std::string_view kPrefix = "infernix-serve: ";
    const std::string output           = strip_ansi(run->output);
    for (std::size_t at = 0; at < output.size();) {
        const std::size_t end       = std::min(output.find('\n', at), output.size());
        const std::string_view line = std::string_view(output).substr(at, end - at);
        if (line.starts_with(kPrefix)) {
            std::string_view reason = line.substr(kPrefix.size());
            while (!reason.empty() && (reason.back() == '\r' || reason.back() == ' ')) { reason.remove_suffix(1); }
            if (!reason.empty()) { return "infernix-serve refused these settings: " + std::string(reason); }
        }
        at = end + 1;
    }
    return "infernix-serve --plan wrote no report (exit status " + std::to_string(run->exit_code) + ")";
}

PlanCapture capture_serve_plan(const std::filesystem::path& executable, const std::filesystem::path& artifact,
                               const std::vector<std::string>& options, const std::filesystem::path& data_dir,
                               std::chrono::milliseconds timeout, const EnvOverlay& env) {
    std::error_code ignored;
    // Resolved here, before the child changes directory (the load does the same for the artifact).
    const std::filesystem::path plans = std::filesystem::absolute(data_dir / "plans", ignored);
    std::filesystem::create_directories(plans, ignored);
    const std::filesystem::path report = plans / ("plan-" + random_token(12) + ".json");
    std::vector<std::string> argv      = {path_utf8(std::filesystem::absolute(artifact, ignored))};
    argv.insert(argv.end(), options.begin(), options.end());
    argv.emplace_back("--plan");
    argv.push_back(path_utf8(report));
    PlanCapture out;
    out.run         = run_capture(executable, argv, timeout, env, data_dir);
    out.report_text = read_file(report);
    std::filesystem::remove(report, ignored);
    // A report counts only from a run that finished with one of --plan's statuses (0 fits, 3 does not fit, 1 no plan,
    // which still carries its error): a plan that timed out or crashed may leave a report behind that says fits.
    if (!out.run || (out.run->exit_code != 0 && out.run->exit_code != 1 && out.run->exit_code != 3)) {
        out.report_text.reset();
    }
    return out;
}

} // namespace infernix::launcher
