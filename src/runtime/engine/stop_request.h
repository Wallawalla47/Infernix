#pragma once

#include <atomic>

namespace infernix::runtime {

// Engine::stop()'s whole effect. Every caller runs `stop_core` (idempotent: it only sets the core's stopping
// state and signals its worker), so a second caller never returns before the core refuses new work, and
// nothing else runs ahead of it: a diagnostic observer must not delay the stop. Returns whether this call
// was the first.
template <class StopCore>
bool begin_stop(std::atomic<bool>& requested, StopCore&& stop_core) noexcept {
    const bool first = !requested.exchange(true);
    stop_core();
    return first;
}

} // namespace infernix::runtime
