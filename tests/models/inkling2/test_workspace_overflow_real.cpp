// Inkling 2's recovery from a unit whose workspace overflowed (GitHub #115) on a real artifact: an injected
// ArenaExhausted at the Engine's work's DeviceArena allocations fails the request in flight with the internal
// "workspace arena exhausted" error, the Engine keeps serving, the prefix cache keeps nothing the failed unit half
// computed and leaves none of its blocks pinned, a queued request completes, and nine failures in a row leave the
// Engine serving (tests/memory_exhausted_recovery.h). Exact route, one lane, plain decoding, prefill chunks of 512.
// Skips (77) without INFERNIX_INKLING2_ARTIFACT.
//
//   INFERNIX_INKLING2_ARTIFACT=out.infernix infernix_inkling2_workspace_overflow_real_test

#include "real_test_env.h"
#include "memory_exhausted_recovery.h"
#include "models/engine_host.h"

#include <cstdio>
#include <cstdlib>
#include <exception>

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_INKLING2_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_INKLING2_ARTIFACT\n");
        return 77;
    }
    namespace overflow = infernix::test::memory_exhausted;
    const overflow::Fault fault = overflow::Fault::from_argument("workspace");
    int failures                = 0;
    try {
        infernix::EngineOptions options;
        options.artifact_path                     = artifact;
        options.max_context                       = 4096;
        options.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(4608);
        options.kv_cache                          = infernix::KvCacheStorage::BFloat16;
        options.prefill_chunk                     = 512;
        options.max_concurrency                   = 1;
        options.max_pending_requests              = 2;
        options.fast_paths                        = false;
        options.context_cache.enabled             = true;
        options.context_cache.host_capacity_bytes = std::size_t{2} << 30U;
        options.speculative.backend               = infernix::SpeculativeBackend::None;
        infernix::Engine engine = infernix::test::start_engine(options);
        // The finish and abort steps are the device shortage's alone (run_all skips them for this fault). A request's
        // work makes one workspace arena allocation (its graphs and buffers are planned at startup) and its decode
        // rounds none, so one count fails each request it reaches.
        overflow::Coverage coverage;
        coverage.swept_failures  = 1;
        coverage.decode_failures = 0;
        failures = overflow::run_all(engine, 700, 24, false, false, fault, coverage);
    } catch (const std::exception& error) {
        fault.request(0);
        std::printf("  FAIL exception: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "all checks passed\n" : "%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
