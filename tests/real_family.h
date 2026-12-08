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
// case runs in the same process; a member runs at most once a process (its file-scope state is set for one run).

namespace infernix::test {

using RealTestEntry = int (*)(int argc, char** argv);

struct RealTestRegistration {
    RealTestRegistration(const char* name, RealTestEntry entry);
};

int run_real_cases(int argc, char** argv);

} // namespace infernix::test

// Defines the test's entry point in place of main: INFERNIX_REAL_TEST(prefix_cache) { ... }.
#define INFERNIX_REAL_TEST(name)                                                                       \
    static int infernix_real_test_##name([[maybe_unused]] int argc, [[maybe_unused]] char** argv);    \
    static const ::infernix::test::RealTestRegistration infernix_real_test_registration_##name{        \
        #name, &infernix_real_test_##name};                                                            \
    static int infernix_real_test_##name([[maybe_unused]] int argc, [[maybe_unused]] char** argv)
