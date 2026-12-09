#pragma once

// Real-artifact tests of one model family link into one executable (tests/cmake/InfernixTests.cmake,
// infernix_add_real_case): each keeps its own entry point, registered under its member name, and the
// family's main runs one case, or several one after another in the same process:
//   infernix_<family>_real_cases <member> [arguments...] [+ <member> [arguments...]]...   (--list: the members)
// A case receives argv[0] = <member> and its own arguments after it. Cases in one process share what the
// process keeps between Engines (the Flash-Next tests' EngineHost: page-locked expert slots, expert records,
// CPU rates), so only the first Engine of the run starts cold; each case still starts its own Engines.
//
// Every case prints "== case <member> [arguments]" before it starts and "-- case <member>: PASSED|FAILED|SKIPPED
// (<seconds> s)" after it; a case's failure or throw does not stop the cases after it. The run's exit code is 0
// when every case passed or skipped and at least one passed, 77 when every case skipped and 1 when any failed.
// A case must leave no process-wide test switch set when it returns or throws (scope_exit.h), since the next
// case runs in the same process. A member runs at most once a process (its file-scope state is set for one run),
// unless it is defined with INFERNIX_REAL_TEST_REPEATABLE: a member whose runs keep nothing between them, which a
// group may run once for each of its argument lists.

namespace infernix::test {

using RealTestEntry = int (*)(int argc, char** argv);

struct RealTestRegistration {
    RealTestRegistration(const char* name, RealTestEntry entry, bool repeatable = false);
};

int run_real_cases(int argc, char** argv);

} // namespace infernix::test

#define INFERNIX_REAL_TEST_DEFINE(name, repeatable)                                                    \
    static int infernix_real_test_##name([[maybe_unused]] int argc, [[maybe_unused]] char** argv);    \
    static const ::infernix::test::RealTestRegistration infernix_real_test_registration_##name{        \
        #name, &infernix_real_test_##name, repeatable};                                                \
    static int infernix_real_test_##name([[maybe_unused]] int argc, [[maybe_unused]] char** argv)

// Defines the test's entry point in place of main: INFERNIX_REAL_TEST(prefix_cache) { ... }.
#define INFERNIX_REAL_TEST(name) INFERNIX_REAL_TEST_DEFINE(name, false)
// The same for a member that may run more than once a process (it keeps no state between runs).
#define INFERNIX_REAL_TEST_REPEATABLE(name) INFERNIX_REAL_TEST_DEFINE(name, true)
