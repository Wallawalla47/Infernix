#pragma once

// The process's EngineHost for the real-model tests (include/infernix/engine.h). On Qwen3.8-Flash-Next every Engine a
// test starts on it takes the SSD expert tier's page-locked slots and the expert records the last Engine left there, so
// it neither page-locks that memory again nor reads those records (about 18 s of a 31 s start on Dense8). On Inkling 2,
// the Qwen3.5 family's resident models, Qwen4 and Mistral 5 Nano a start of the same weights as the last Engine's takes its
// loaded model instead of reading and uploading it (about 3 s of an 18-21 GiB model, 13 s of Nano with its page-locked
// experts; LoadSummary::weights_reused). Each start still
// plans, sizes and fills its own state and captures its own graphs; the tests that compare a start with a fresh one
// (test_engine_host_real.cpp) construct without it. Never destroyed: its memory goes with the process, after the CUDA
// runtime's teardown could no longer free it. What it keeps is allocated between Engines: Engine::plan and an Engine
// not on the host read the free memory with it, so a test releases it first (engine_host().release()).

#include "infernix/engine.h"

#include <cstdlib>
#include <utility>

namespace infernix::test {

inline EngineHost& engine_host() {
    static EngineHost* const host = new EngineHost();
    return *host;
}

// INFERNIX_TEST_FRESH_STARTS set: start_engine starts every Engine without the host, each loading its weights (to
// compare a run with the host's reuse against one without).
inline bool fresh_starts() {
    static const bool fresh = std::getenv("INFERNIX_TEST_FRESH_STARTS") != nullptr;
    return fresh;
}

// An Engine of `options` on the process's host (without it under INFERNIX_TEST_FRESH_STARTS).
inline Engine start_engine(EngineOptions options) {
    if (fresh_starts()) { return Engine(std::move(options)); }
    return Engine(std::move(options), engine_host());
}

} // namespace infernix::test
