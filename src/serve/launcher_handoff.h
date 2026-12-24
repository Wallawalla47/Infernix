#pragma once

// A standalone server offers its original invocation to a local launcher. The name is its
// per-process live.instance_id from /metrics. No command line or stop operation goes over HTTP.
// The OS drops the offer on exit, even after a crash. Launcher children never offer themselves.

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace infernix::serve {

inline constexpr char kManagedServer[] = "INFERNIX_LAUNCHER_MANAGED";
inline constexpr std::size_t kHandoffBytes = 1 << 20;

class LauncherHandoff {
public:
    LauncherHandoff() = default;
    LauncherHandoff(const LauncherHandoff&) = delete;
    LauncherHandoff& operator=(const LauncherHandoff&) = delete;

    // Called once, after binding and before accepting requests. Failure only disables takeover.
    bool offer(const std::string& id, int port, int argc, char** argv, const std::string& artifact, const std::string& log,
               void (*terminate)()) noexcept {
        if (std::getenv(kManagedServer)) { return true; }
        try {
            const auto cwd = std::filesystem::current_path().u8string();
            const std::string text = nlohmann::json{
                {"id", id}, {"port", port}, {"cwd", std::string(cwd.begin(), cwd.end())},
                {"args", std::vector<std::string>(argv + 1, argv + argc)}, {"artifact", artifact}, {"log", log}}.dump();
            if (text.size() >= kHandoffBytes) { return false; }
            const std::string name = "infernix-" + id;
#ifdef _WIN32
            mapping_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                          static_cast<DWORD>(kHandoffBytes), name.c_str());
            if (!mapping_ || GetLastError() == ERROR_ALREADY_EXISTS) { return false; }
            void* view = MapViewOfFile(mapping_, FILE_MAP_WRITE, 0, 0, kHandoffBytes);
            if (!view) { return false; }
            std::memcpy(view, text.c_str(), text.size() + 1);
            UnmapViewOfFile(view);
            // CTRL_BREAK cannot target a process in another console. Use the same Terminate
            // handler, woken by a per-instance event, even when all HTTP workers are occupied.
            stop_ = CreateEventA(nullptr, TRUE, FALSE, (name + "-stop").c_str());
            if (!stop_ || GetLastError() == ERROR_ALREADY_EXISTS) { return false; }
            done_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!done_) { return false; }
            waiter_ = std::thread([this, terminate] {
                const HANDLE events[] = {done_, stop_};
                if (WaitForMultipleObjects(2, events, FALSE, INFINITE) == WAIT_OBJECT_0 + 1) { terminate(); }
            });
            return true;
#elif defined(__linux__)
            (void)terminate; // SIGTERM through a pidfd reaches the existing signal handler.
            fd_ = memfd_create(name.c_str(), MFD_CLOEXEC);
            return fd_ >= 0 && ::write(fd_, text.data(), text.size()) == static_cast<ssize_t>(text.size());
#else
            return false;
#endif
        } catch (...) { return false; }
    }

    ~LauncherHandoff() {
#ifdef _WIN32
        if (waiter_.joinable()) {
            SetEvent(done_);
            waiter_.join();
        }
        if (done_) { CloseHandle(done_); }
        if (stop_) { CloseHandle(stop_); }
        if (mapping_) { CloseHandle(mapping_); }
#elif defined(__linux__)
        if (fd_ >= 0) { ::close(fd_); }
#endif
    }

private:
#ifdef _WIN32
    HANDLE mapping_ = nullptr;
    HANDLE stop_ = nullptr;
    HANDLE done_ = nullptr;
    std::thread waiter_;
#elif defined(__linux__)
    int fd_ = -1;
#endif
};

} // namespace infernix::serve
