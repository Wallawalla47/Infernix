#pragma once

// A unit that outgrows what the start sized for it (core/plan_exceeded.h): a check of the Program is made to answer no, once
// for each place a request reaches, from its binding to its last round. The request fails with an internal error and nobody
// else does: the Engine serves on, and the next request, cached blocks included, returns its reference.

#include "core/plan_exceeded.h"
#include "models/conformance/family_record.h"
#include "runtime/contract/execution.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace infernix::test::conformance {

inline int plan(const FamilyRecord& family, const char* artifact) {
    int failures  = 0;
    Engine engine = start_engine(start_options(family, artifact, 1));

    const Tokens other = prompt(engine, 700, 40), asked = prompt(engine, 500, 41);
    const Tokens cold_other = generate(engine, other, 24, false).tokens, cold = generate(engine, asked, 40, true).tokens;
    const std::uint64_t recoveries = engine.runtime_stats().workspace_overflow_recoveries;

    std::uint32_t failed = 0;
    bool reached         = true;
    for (std::uint64_t n = 1; reached && n < 100000; n = n < 12 ? n + 1 : n + n / 4) {
        const std::uint64_t injected = testing::plan_exceeded_injections();
        runtime::testing::request_plan_fault(n);
        std::string error;
        Tokens reply;
        try {
            reply = generate(engine, asked, 40, true).tokens;
        } catch (const std::exception& refused) { error = refused.what(); }
        runtime::testing::request_plan_fault(0);
        reached                 = testing::plan_exceeded_injections() != injected;
        const std::string label = "check " + std::to_string(n);
        if (!reached) {
            failures += check(error.empty() && reply == cold, label + " is past the request's last: it returned its reference");
            break;
        }
        ++failed;
        failures += check(!error.empty(), label + ": its request fails (" + error.substr(0, 110) + ")");
        failures += check(generate(engine, other, 24, true).tokens == cold_other, label + ": the next request returns its reference");
    }
    failures += check(failed >= 3 && !reached, "the checks of a whole request were reached (" + std::to_string(failed) + " tried)");
    failures += check(engine.runtime_stats().workspace_overflow_recoveries == recoveries + failed, "each is counted once");
    failures += check(generate(engine, asked, 40, true).tokens == cold, "the request itself returns its reference again");
    return failures;
}

} // namespace infernix::test::conformance
