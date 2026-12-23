#pragma once

// Two small rules of the Engine's request path that more than one site applies (candidates RX-451, RX-452).

#include "infernix/types/generation.h"
#include "runtime/contract/execution.h"

#include <chrono>
#include <exception>

namespace infernix::runtime {

// An explicit pending deadline (Engine::submit's argument; the default value means none) that has already passed at
// `now`. The queue-free zero-output answer refuses such a request as QueueTimeout, as EngineCore::submit does
// (which compares the resolved deadline: a default one is a timeout after submission and is never expired at it).
[[nodiscard]] inline bool explicit_deadline_expired(std::chrono::steady_clock::time_point now,
                                                    std::chrono::steady_clock::time_point deadline) noexcept {
    return deadline != std::chrono::steady_clock::time_point{} && now >= deadline;
}

// Seals a cancelled lane's final output (the output session's terminal preview, which copies live decoder state and
// can fail on the Host). A failure is returned, not thrown, with the half-built preview discarded: the caller releases
// the request's lane as a cancelled one is and fails that request alone, so the other requests keep running. Null:
// the preview is ready to commit.
template <class OutputSession>
[[nodiscard]] std::exception_ptr preview_cancelled_terminal(OutputSession& output) {
    try {
        testing::engine_fault_point(testing::EngineFaultSite::CancelledTerminalPreview);
        (void)output.preview_terminal(FinishReason::Cancelled);
        return nullptr;
    } catch (const std::exception&) {
        const std::exception_ptr failure = std::current_exception();
        output.discard_preview();
        return failure;
    }
}

} // namespace infernix::runtime
