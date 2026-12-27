#pragma once

// Recovery from a unit that ran out of device memory (tests/memory_exhausted_recovery.h's steps) on one lane.

#include "memory_exhausted_recovery.h"
#include "models/conformance/family_record.h"

namespace infernix::test::conformance {

inline int memory(const FamilyRecord& family, const char* artifact) {
    EngineOptions options        = start_options(family, artifact, 1);
    options.max_context          = 4608; // room for the steps' requests beside cached blocks, in a pool one lane can fill (Nano takes no larger)
    options.kv_capacity          = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.max_pending_requests = 2;
    Engine engine                = start_engine(std::move(options));
    // Where the family's record does not claim it, a cancelled request's release may issue no device work, nor a finish on
    // this route: the faults that fired are reported, their outcomes checked all the same.
    int failures = 0;
    for (const auto& fault : {memory_exhausted::Fault::before(), memory_exhausted::Fault::at_wait()}) {
        failures += memory_exhausted::run_all(engine, 700, 24, family.cancel_aborts, false, fault, {.swept_failures = 3});
    }
    // Last: its bound step stops the Engine.
    return failures + memory_exhausted::run_all(engine, 700, 24, family.cancel_aborts, false, memory_exhausted::Fault::memory(), family.memory_coverage);
}

} // namespace infernix::test::conformance
