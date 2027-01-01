#include "serve/keep_awake.h"

#include <algorithm>
#include <cstddef>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace infernix::serve {

struct KeepAwake::State {
    std::mutex mutex;
    std::condition_variable changed;
    Request request;
    std::chrono::milliseconds linger{0};
    std::chrono::milliseconds retry{0};
    std::chrono::steady_clock::time_point retry_at{};
    void backoff() {
        retry = std::clamp(2 * retry, std::chrono::milliseconds{10}, std::chrono::milliseconds{60'000});
        retry_at = std::chrono::steady_clock::now() + retry;
    }
    std::size_t holds = 0;
    bool awake        = false;
    bool stopping     = false;
    std::chrono::steady_clock::time_point released{}; // when the last hold ended
};

KeepAwake::KeepAwake(std::chrono::milliseconds linger, Request request) : state_(std::make_shared<State>()) {
    state_->linger  = linger;
    state_->request = std::move(request);
    if (state_->request) { thread_ = std::thread([this] { run(); }); }
}

KeepAwake::~KeepAwake() {
    if (!thread_.joinable()) { return; }
    {
        const std::lock_guard lock(state_->mutex);
        state_->stopping = true;
    }
    state_->changed.notify_all();
    thread_.join();
}

void KeepAwake::run() {
    State& s = *state_;
    std::unique_lock lock(s.mutex);
    while (!s.stopping) {
        const bool desired = s.holds != 0;
        if (desired == s.awake) {
            s.changed.wait(lock);
            continue;
        }
        const auto until = desired ? s.retry_at : std::max(s.released + s.linger, s.retry_at);
        if (std::chrono::steady_clock::now() < until) {
            s.changed.wait_until(lock, until);
        } else if (s.request(desired)) {
            s.awake = desired;
            s.retry = {};
            s.retry_at = {};
        } else {
            // Failed withdrawal leaves a standing request. Never stack another on it.
            s.backoff();
        }
    }
    if (s.awake) { (void)s.request(false); } // refused: closing the request (below) ends it
    s.awake   = false;
    s.request = nullptr; // a later hold makes none
}

KeepAwake::Hold KeepAwake::hold() {
    if (!thread_.joinable()) { return {}; }
    const std::lock_guard lock(state_->mutex);
    if (!state_->request) { return {}; }
    if (++state_->holds == 1) {
        state_->retry = {};
        state_->retry_at = {};
        if (!state_->awake && !(state_->awake = state_->request(true))) { state_->backoff(); }
        state_->changed.notify_all();
    }
    return Hold(state_);
}

bool KeepAwake::awake() const {
    const std::lock_guard lock(state_->mutex);
    return state_->awake;
}

void KeepAwake::Hold::release() noexcept {
    if (state_ == nullptr) { return; }
    {
        const std::lock_guard lock(state_->mutex);
        if (--state_->holds == 0) { state_->released = std::chrono::steady_clock::now(); }
    }
    state_->changed.notify_all();
    state_.reset();
}

KeepAwake::Hold::~Hold() { release(); }

KeepAwake::Hold& KeepAwake::Hold::operator=(Hold&& other) noexcept {
    if (this != &other) {
        release();
        state_ = std::move(other.state_);
    }
    return *this;
}

KeepAwake::Request KeepAwake::system_request() {
#ifdef _WIN32
    wchar_t reason[] = L"Infernix is working (a request or a download)"; // what `powercfg /requests` shows
    REASON_CONTEXT context{};
    context.Version                   = POWER_REQUEST_CONTEXT_VERSION;
    context.Flags                     = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
    context.Reason.SimpleReasonString = reason;
    const HANDLE handle               = ::PowerCreateRequest(&context);
    if (handle == INVALID_HANDLE_VALUE || handle == nullptr) { return {}; }
    const std::shared_ptr<void> owned(handle, [](HANDLE h) { ::CloseHandle(h); });
    return [owned](bool on) {
        return (on ? ::PowerSetRequest(owned.get(), PowerRequestSystemRequired) : ::PowerClearRequest(owned.get(), PowerRequestSystemRequired)) != 0;
    };
#else
    return {};
#endif
}

} // namespace infernix::serve
