#include "core/plan_exceeded.h"

#include <atomic>

namespace infernix {
namespace {
// This thread's countdown (0: disarmed), valid while the generation it was armed in is current. Production threads, never
// armed, pay the one countdown test.
thread_local std::uint64_t t_countdown  = 0;
thread_local std::uint64_t t_generation = 0;
std::atomic<std::uint64_t> g_generation{0};
std::atomic<std::uint64_t> g_injections{0};
} // namespace

bool within_plan(bool fits) noexcept {
    if (t_countdown == 0) [[likely]] { return fits; }
    if (t_generation != g_generation.load(std::memory_order_acquire)) {
        t_countdown = 0; // disarmed from another thread
        return fits;
    }
    if (--t_countdown != 0) { return fits; }
    g_injections.fetch_add(1, std::memory_order_relaxed);
    return false;
}

namespace testing {
void arm_plan_exceeded_here(std::uint64_t after) noexcept {
    t_generation = g_generation.load(std::memory_order_acquire);
    t_countdown  = after;
}
void disarm_plan_exceeded_everywhere() noexcept { g_generation.fetch_add(1, std::memory_order_acq_rel); }
std::uint64_t plan_exceeded_injections() noexcept { return g_injections.load(std::memory_order_relaxed); }
} // namespace testing

} // namespace infernix
