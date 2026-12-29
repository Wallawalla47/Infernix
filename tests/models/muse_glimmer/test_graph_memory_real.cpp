// The room that a start of the real Muse Glimmer 1.5 plans for its CUDA graphs holds what they take (IC-D481): the KV pool is sized against it, so a
// graph beyond it eats the room left free for other programs. With the drafter's trees, whose widest calls took more than the plan knew, on one, two and
// four lanes, with rounds of at most 64 columns, and without a drafter.
//
//   INFERNIX_TEST_MUSE_TARGET_ARTIFACT, INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT (skips without both)

#include "infernix/engine.h"
#include "models/engine_host.h"
#include "real_test_env.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string_view>

int main() {
    using namespace infernix;
    const char* const target = test::test_env("INFERNIX_TEST_MUSE_TARGET_ARTIFACT");
    const char* const draft  = test::test_env("INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT");
    if (target == nullptr || draft == nullptr) {
        std::printf("SKIP: INFERNIX_TEST_MUSE_TARGET_ARTIFACT and INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT are needed\n");
        return 77;
    }
    struct Case {
        const char* name;
        std::uint32_t lanes, columns; // of a round, 0: as many as the start chooses
        bool drafted;
    };
    int failures = 0;
    try {
        for (const Case& c : {Case{"trees, one lane", 1, 0, true}, {"trees, two lanes", 2, 0, true}, {"trees, four lanes", 4, 0, true}, {"trees of 64 columns", 1, 64, true}, {"no drafter", 1, 0, false}}) {
            EngineOptions options;
            options.artifact_path   = target;
            options.max_context     = 8192;
            options.max_concurrency = c.lanes;
            options.kv_cache        = KvCacheStorage::Int8Group64;
            options.kv_capacity     = KvCapacityPolicy::explicit_capacity(std::uint64_t{c.lanes + 1} * 8192);
            if (c.drafted) {
                options.speculative.backend           = SpeculativeBackend::DFlash2;
                options.speculative.draft_model       = std::string_view(draft) == target ? "" : draft; // or the artifact's own
                options.speculative.draft_tokens_auto = true;
                if (c.columns != 0) { options.speculative.draft_tree_nodes.fill(c.columns); }
            }
            const Engine engine        = test::start_engine(options);
            const MemorySummary memory = engine.memory_summary();
            // A later start may take nothing new: the driver keeps what an earlier one of the process gave back.
            const bool held = memory.cuda_graph_allowance_bytes != 0 && memory.cuda_graph_measured_bytes <= memory.cuda_graph_allowance_bytes;
            std::printf("%s %s: %.0f MiB used of %.0f planned\n", held ? "ok  " : "FAIL", c.name, static_cast<double>(memory.cuda_graph_measured_bytes) / 1048576.0,
                        static_cast<double>(memory.cuda_graph_allowance_bytes) / 1048576.0);
            failures += held ? 0 : 1;
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
