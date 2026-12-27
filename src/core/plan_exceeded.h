#pragma once

#include <cstdint>
#include <stdexcept>

namespace infernix {

// A unit is wider or longer than something sized at the start: a table, a workspace, its reserved KV pages. The policy that
// chose the unit and the plan that sized the store disagree, which is a defect, but the check that finds it stands before
// anything is written past the plan. So inside an Engine unit it costs the running requests, as core/arena.h's ArenaExhausted
// does, and the Engine serves on (docs/maintainer/engine-architecture.md, failure handling). A broken ownership or a wrong
// state is no such thing: it stays a std::logic_error and ends the Engine.
class PlanExceeded : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

// What every such check asks: `if (!within_plan(columns <= capacity)) { throw PlanExceeded("..."); }`. It answers `fits`,
// but for a check a test has armed.
[[nodiscard]] bool within_plan(bool fits) noexcept;

namespace testing {
// The `after`-th within_plan this thread asks from now on answers false, as if the unit had outgrown its plan there. 0 disarms
// this thread. The Engine's worker arms itself (runtime::testing::request_plan_fault).
void arm_plan_exceeded_here(std::uint64_t after) noexcept;
// Disarms every thread's countdown at once, from any thread (each armed thread's next check sees it).
void disarm_plan_exceeded_everywhere() noexcept;
// Checks that answered false for it so far (all threads).
[[nodiscard]] std::uint64_t plan_exceeded_injections() noexcept;
} // namespace testing

} // namespace infernix
