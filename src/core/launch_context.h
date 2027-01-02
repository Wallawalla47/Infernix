#pragma once

#include <cstdint>

namespace infernix {

// CUDA assigns a new ID even when a destroyed context's handle or ordinal is reused.
struct LaunchContext {
    std::uint64_t id;
    int multiprocessors;
};

// The generation and scoring workers keep one context for their entire thread
// lifetime. Other callers (including standalone Ops) may switch between calls.
void bind_launch_worker();
[[nodiscard]] LaunchContext launch_context();

// Per launch thread and kernel specialization. Only publish a successful
// configuration. Reconfiguring after a switch is harmless and bounds storage.
class LaunchSetting {
public:
    template <class Configure>
    void ensure(LaunchContext context, Configure configure) {
        if (ready_ && id_ == context.id) { return; }
        configure();
        id_ = context.id;
        ready_ = true;
    }

private:
    std::uint64_t id_ = 0;
    bool ready_ = false;
};

} // namespace infernix
