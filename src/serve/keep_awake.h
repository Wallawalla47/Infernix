#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace infernix::serve {

// Windows' sleep timer counts the keyboard, the mouse and power requests, never what the CPU, the GPU or the disk do: a PC left to
// an agent's run or a long download falls asleep in the middle of it. One KeepAwake is one power request ("the system is
// required"; the screen may still turn off), made with the first piece of work that holds it and withdrawn `linger` after the
// last. Elsewhere than on Windows it does nothing. Thread-safe.
class KeepAwake {
    struct State;

public:
    // Makes (true) or withdraws (false) the request; false when the system refused.
    using Request = std::function<bool(bool)>;

    // `linger`: an agent's next request follows once its tools have run, so the PC stays awake between the two.
    explicit KeepAwake(std::chrono::milliseconds linger, Request request = system_request());
    ~KeepAwake(); // withdraws it; a hold that outlives this does nothing more
    KeepAwake(const KeepAwake&)            = delete;
    KeepAwake& operator=(const KeepAwake&) = delete;

    // A piece of work, from its start to this object's end.
    class Hold {
    public:
        Hold() noexcept = default;
        ~Hold();
        Hold(Hold&&) noexcept = default;
        Hold& operator=(Hold&& other) noexcept;

    private:
        friend class KeepAwake;
        explicit Hold(std::shared_ptr<State> state) noexcept : state_(std::move(state)) {}
        void release() noexcept;
        std::shared_ptr<State> state_;
    };
    [[nodiscard]] Hold hold();

    // Whether the request stands now.
    [[nodiscard]] bool awake() const;

    // The process's own request to Windows; empty elsewhere, or where Windows makes none.
    [[nodiscard]] static Request system_request();

private:
    void run();

    std::shared_ptr<State> state_;
    std::thread thread_; // withdraws the request once it has lingered; none without a Request
};

} // namespace infernix::serve
