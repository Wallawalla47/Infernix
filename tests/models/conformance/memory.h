#pragma once

// Recovery from a unit that ran out of device memory (tests/memory_exhausted_recovery.h's steps) on one lane.

#include "memory_exhausted_recovery.h"
#include "models/conformance/family_record.h"

namespace infernix::test::conformance {

inline int memory(const FamilyRecord& family, const char* artifact) {
    EngineOptions options        = start_options(family, artifact, 1);
    options.max_context          = 4096;
    options.kv_capacity          = KvCapacityPolicy::explicit_capacity(4608);
    options.max_pending_requests = 2;
    Engine engine                = start_engine(std::move(options));
    // A cancelled request's lane is released inside the round's commit, and a finish on this route may issue no device
    // work: the faults that fired are reported, their outcomes checked all the same.
    return memory_exhausted::run_all(engine, 700, 24, false, false, memory_exhausted::Fault::memory(), family.memory_coverage);
}

} // namespace infernix::test::conformance
