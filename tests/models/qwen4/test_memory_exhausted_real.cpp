// Recovery from a unit out of device memory on a Qwen4 artifact (fix sweep FS-01), or with the argument
// `workspace` from a unit whose workspace overflowed (GitHub #115): see tests/memory_exhausted_recovery.h for the
// steps. Exact route, one lane. Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact
// (INFERNIX_QWEN4_NGRAM: its volume).
//
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer infernix_qwen4_memory_exhausted_real_test
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer infernix_qwen4_workspace_overflow_real_test

#include "real_test_env.h"
#include "real_family.h"
#include "models/engine_host.h"
#include "memory_exhausted_recovery.h"

#include <cstdio>
#include <cstdlib>
#include <exception>

INFERNIX_REAL_TEST(memory_exhausted) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    const auto fault  = infernix::test::memory_exhausted::Fault::from_argument(argc > 1 ? argv[1] : "");
    int failures = 0;
    try {
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        if (ngram != nullptr && *ngram != '\0') { options.ngram_volume_path = ngram; }
        options.max_context          = 4096;
        options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(4608);
        options.prefill_chunk        = 512;
        options.kv_cache             = infernix::KvCacheStorage::Int8Group64;
        options.max_concurrency      = 1;
        options.max_pending_requests = 2;
        options.fast_paths           = false;
        // The finish issues device work only when the request's rounds met the n-gram gate (run_all): its faults are
        // reported, not required. A table held in RAM gates no round (the FP8 Qwen4-35B-A3B's, 2026-12-13: none
        // fired), and a volume-read one only rounds whose rows its row cache misses.
        infernix::Engine engine(options, infernix::test::engine_host());
        failures = infernix::test::memory_exhausted::run_all(engine, 700, 24, false, false, fault);
    } catch (const std::exception& error) {
        fault.request(0);
        std::printf("  FAIL exception: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "all checks passed\n" : "%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
