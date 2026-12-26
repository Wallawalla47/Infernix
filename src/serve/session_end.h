#pragma once

// Sign-out, restart and shutdown on Windows. A program that has loaded user32.dll is not told of them through its
// console control handler (Microsoft, SetConsoleCtrlHandler): it needs a window that takes WM_QUERYENDSESSION and
// WM_ENDSESSION. This is that window, never shown, on a thread of its own, for infernix-serve and the launcher alike.
// Header-only: the launcher links nothing of serve's. Empty elsewhere (SIGTERM is what a Linux session sends).

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <functional>
#include <future>
#include <thread>
#include <utility>

namespace infernix::serve {

class SessionEndWindow {
public:
    struct Options {
        const wchar_t* title = L"Infernix"; // what Windows calls the program while it waits for it
        // The order Windows ends a user's programs in: a higher level first (SetProcessShutdownParameters; programs
        // have 0x280 unless they say otherwise). 0: left as it is.
        unsigned long level = 0;
    };

    // `stop` stops the program in order and returns once that is done: Windows may end the process as soon as it does.
    // `saving` says whether a prefix cache is saved meanwhile. Both run on the window's thread.
    SessionEndWindow(std::function<void()> stop, std::function<bool()> saving, Options options)
        : stop_(std::move(stop)), saving_(std::move(saving)), options_(options) {
        std::promise<HWND> created;
        std::future<HWND> window = created.get_future();
        thread_                  = std::thread([this, &created] { run(created); });
        window_                  = window.get();
    }
    ~SessionEndWindow() {
        // Sent, not posted: it arrives only once a WM_ENDSESSION that is stopping the program has returned.
        if (window_ != nullptr) { SendMessageW(window_, WM_CLOSE, 0, 0); }
        thread_.join();
    }
    SessionEndWindow(const SessionEndWindow&)            = delete;
    SessionEndWindow& operator=(const SessionEndWindow&) = delete;

    // Null when no window could be made (a sign-out then ends the program as before).
    [[nodiscard]] HWND window() const noexcept { return window_; }

private:
    static constexpr const wchar_t* kClass = L"InfernixSessionEnd";

    void run(std::promise<HWND>& created) {
        WNDCLASSW description{};
        description.lpfnWndProc   = &procedure;
        description.hInstance     = GetModuleHandleW(nullptr);
        description.lpszClassName = kClass;
        RegisterClassW(&description); // a second window of this process finds it registered
        // A top-level window, not a message-only one: that would get no broadcast.
        const HWND window = CreateWindowExW(0, kClass, options_.title, WS_OVERLAPPED, 0, 0, 0, 0, nullptr, nullptr,
                                            description.hInstance, this);
        if (window != nullptr && options_.level != 0) { SetProcessShutdownParameters(options_.level, 0); }
        created.set_value(window);
        if (window == nullptr) { return; }
        MSG message;
        while (GetMessageW(&message, nullptr, 0, 0) > 0) { DispatchMessageW(&message); }
    }

    static LRESULT CALLBACK procedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
        if (message == WM_NCCREATE) {
            SetWindowLongPtrW(window, GWLP_USERDATA,
                              reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(lparam)->lpCreateParams));
        }
        auto* self = reinterpret_cast<SessionEndWindow*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        switch (message) {
        case WM_QUERYENDSESSION:
            // Never refused. While a cache is being saved, Windows is asked to wait and told why.
            if (self->saving_()) { ShutdownBlockReasonCreate(window, L"Saving the prefix cache"); }
            return TRUE;
        case WM_ENDSESSION:
            if (wparam != FALSE && !self->stopped_) {
                self->stopped_ = true;
                self->stop_();
            }
            ShutdownBlockReasonDestroy(window); // stopped, or the shutdown was cancelled
            return 0;
        case WM_CLOSE: DestroyWindow(window); return 0;
        case WM_DESTROY: PostQuitMessage(0); return 0;
        default: return DefWindowProcW(window, message, wparam, lparam);
        }
    }

    std::function<void()> stop_;
    std::function<bool()> saving_;
    Options options_;
    std::thread thread_;
    HWND window_  = nullptr;
    bool stopped_ = false;
};

} // namespace infernix::serve

#endif
