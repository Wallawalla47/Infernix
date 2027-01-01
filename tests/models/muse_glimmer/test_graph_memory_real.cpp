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

// Verify the public census after the worker has completed a request. The text-only
// control and vision runs use the same shape and host embedding.
int census(const char* path) {
    using namespace infernix;
    std::uint64_t text_workspace = 0;
    for (int mode = 0; mode < 3; ++mode) {
        EngineOptions o;
        o.artifact_path = path;
        o.embedding_host = true;
        o.max_context = 4096;
        o.kv_capacity = KvCapacityPolicy::explicit_capacity(8192);
        o.kv_cache = KvCacheStorage::Int8Group64;
        o.context_cache.enabled = false;
        o.speculative.backend = SpeculativeBackend::None;
        o.enable_vision = mode != 0;
        o.vision_offload = mode == 2 ? VisionOffload::On : VisionOffload::Off;
        auto engine = test::start_engine(o);
        PromptInput input;
        ChatMessage user;
        user.role = ChatRole::User;
        user.parts.push_back({.text = "Hello"});
        input.messages.push_back(std::move(user));
        RequestOptions request;
        request.execution.requested_output_tokens = 2;
        (void)engine.generate(engine.prepare(std::move(input)), request);
        const auto summary = engine.memory_summary();
        const auto stats = engine.runtime_stats();
        const auto& d = stats.memory.device;
        if (!mode) { text_workspace = d.workspace; }
        std::printf("mode %d host weights %llu workspace %llu staging %llu\n", mode,
                    static_cast<unsigned long long>(stats.memory.host.weights),
                    static_cast<unsigned long long>(d.workspace), static_cast<unsigned long long>(d.staging));
        if (!stats.memory.host.weights || (mode == 2) != (d.staging != 0) ||
            (mode && d.workspace < text_workspace + (100U << 20)) ||
            d.weights != summary.weights.capacity_bytes || d.drafter ||
            d.workspace + d.staging != summary.workspace.capacity_bytes) { return 1; }
    }
    return 0;
}

int main(int argc, char** argv) {
    using namespace infernix;
    if (argc == 2 && std::string_view(argv[1]) == "--census") {
        const char* vision = test::test_env("INFERNIX_TEST_MUSE_VISION_ARTIFACT");
        try { return vision ? census(vision) : 77; }
        catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
    }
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
