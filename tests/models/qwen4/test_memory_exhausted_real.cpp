// Recovery from a unit out of device memory on a Qwen4 artifact (fix sweep FS-01), or with the argument
// `workspace` from a unit whose workspace overflowed (GitHub #115): see tests/memory_exhausted_recovery.h for the
// steps. Exact route, one lane. Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact
// (INFERNIX_QWEN4_NGRAM: its volume).
//
// With the argument `commit_wait` (and INFERNIX_QWEN4_DFLASH2: the drafter's companion, or "bundled"): a shortage while the host waits for a DFlash2
// round's results, whose commit graph then waits behind its gate. The request fails with the shortage's error within seconds and the next one gives its
// reference (IC-D161: the recovery waited for the device, which waited for the gate, until its bound of 120 s; the next request then failed on the word
// that the gate had left).
//
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer infernix_qwen4_memory_exhausted_real_test
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer infernix_qwen4_workspace_overflow_real_test
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer INFERNIX_QWEN4_DFLASH2=bundled infernix_qwen4_commit_wait_real_test

#include "real_test_env.h"
#include "real_family.h"
#include "models/engine_host.h"
#include "memory_exhausted_recovery.h"
#include "dflash2_drafter.h"
#include "models/qwen4/program/commit_wait_testing.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>
#include <utility>

namespace {

int commit_wait(infernix::EngineOptions options, const char* drafter) {
    namespace me = infernix::test::memory_exhausted;
    options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
    options.speculative.draft_tokens = 7;
    options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
    infernix::Engine engine(options, infernix::test::engine_host());
    const auto prompt           = me::synthetic_tokens(700, 7);
    const me::Outcome reference = me::run(engine, prompt, 48, false);
    int failures                = me::check(reference.error.empty(), "the reference request completed" + (reference.error.empty() ? std::string() : " (error '" + reference.error + "')"));
    for (int i = 0; i < 2; ++i) {
        const std::uint64_t injected = infernix::testing::memory_exhausted_injections();
        infernix::models::qwen4::testing::fail_next_commit_wait();
        const auto start          = std::chrono::steady_clock::now();
        const me::Outcome failed  = me::run(engine, prompt, 48, false);
        const double seconds      = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const me::Outcome after   = me::run(engine, prompt, 48, false);
        std::printf("   the failing request ended after %.2f s\n", seconds);
        failures += me::check(infernix::testing::memory_exhausted_injections() == injected + 1, "a round's wait for its results found no device memory");
        failures += me::check(failed.error.find("out of device memory") != std::string::npos, "its request failed with the shortage's error (got '" + failed.error + "')");
        failures += me::check(seconds < 30.0, "the Engine recovered without waiting for the commit gate's bound");
        failures += me::check(after.error.empty() && after.tokens == reference.tokens,
                              "the next request gave its reference" + (after.error.empty() ? std::string() : " (error '" + after.error + "')"));
    }
    std::printf(failures == 0 ? "all checks passed\n" : "%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}

} // namespace

INFERNIX_REAL_TEST(memory_exhausted) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    const bool gated  = argc > 1 && std::string_view(argv[1]) == "commit_wait";
    const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (gated && (drafter == nullptr || *drafter == '\0')) {
        std::printf("SKIP: INFERNIX_QWEN4_DFLASH2 is not set\n");
        return 77;
    }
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
        if (gated) { return commit_wait(std::move(options), drafter); }
        // The finish issues device work only when the request's rounds met the n-gram gate (run_all): its faults are
        // reported, not required. A table held in RAM gates no round (the FP8 Qwen4-35B-A3B's, 2026-12-13: none
        // fired), and a volume-read one only rounds whose rows its row cache misses.
        infernix::Engine engine(options, infernix::test::engine_host());
        if (!fault.workspace) { // first: the steps below end with a stopped Engine
            for (const auto& early : {infernix::test::memory_exhausted::Fault::before(), infernix::test::memory_exhausted::Fault::at_wait()}) {
                failures += infernix::test::memory_exhausted::run_all(engine, 700, 24, false, false, early, {.swept_failures = 3});
            }
        }
        failures += infernix::test::memory_exhausted::run_all(engine, 700, 24, false, false, fault);
    } catch (const std::exception& error) {
        fault.request(0);
        std::printf("  FAIL exception: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "all checks passed\n" : "%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
