// Where --max-context auto puts the routed experts of a Qwen4-35B-A3B as the free VRAM shrinks (Engine::plan alone: no weight is read). A smaller card is this
// one with more --vram-headroom-mib.
//
//   room for 49,152 tokens beside the experts: they stay in VRAM;
//   for 8,192 at the default prompt chunk: half the chunk makes room for 32,768 or more, and they stay (IC-122);
//   2 GiB less: they go to RAM, with the context of an offloaded start;
//   room for 40,000 tokens without the low-bit copies of a head (EngineOptions::head_screens off) and not a byte more: the default start leaves the output
//   head's 5-bit copy out, and its context is shorter by the drafter's 2-bit screen alone (75 MB where the artifact stores one).
//
// Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4-35B-A3B artifact whose experts fit this card (INFERNIX_QWEN4_NGRAM: its n-gram volume).

#include "real_family.h"
#include "real_test_env.h"
#include "resident_experts.h"
#include "infernix/engine.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

namespace {

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

bool resident(const infernix::EnginePlan& plan) { return plan.vram.expert_frames.value_or(0) == 0 && plan.vram.expert_cache_bytes.value_or(0) == 0; }

} // namespace

INFERNIX_REAL_TEST(resident_room) {
    (void)argc, (void)argv;
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    try {
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        if (const char* volume = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); volume != nullptr) { options.ngram_volume_path = volume; }
        options.max_context_auto               = true;
        options.kv_capacity.mode               = infernix::KvCapacityMode::Automatic; // as the server starts it: the KV cache follows the context
        options.kv_capacity.explicit_tokens    = 0;
        options.max_concurrency                = 2;
        options.kv_cache                       = infernix::KvCacheStorage::Int8Group64;
        options.speculative.backend            = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens_auto  = true;
        const infernix::EnginePlan whole = infernix::Engine::plan(options);
        if (whole.architecture != "Qwen4MoeForCausalLM" || !whole.fits || !resident(whole)) {
            std::printf("SKIP: the experts do not fit this card now (%s)\n", whole.error.c_str());
            return 77;
        }
        const double token        = static_cast<double>(whole.vram.kv_bytes) / whole.vram.kv_tokens;
        const std::uint64_t fixed = whole.vram.planned_bytes - whole.vram.kv_bytes; // everything but the KV cache, at the default chunk
        std::printf("  free %.2f GiB; planned %.2f beside %u tokens of KV (%.0f bytes each)\n", static_cast<double>(whole.gpu.free_bytes) / (1ULL << 30),
                    static_cast<double>(fixed) / (1ULL << 30), whole.vram.kv_tokens, token);
        const auto with_room = [&](double tokens, std::int64_t more) {
            infernix::EngineOptions smaller = options;
            const auto needed = static_cast<std::int64_t>(fixed) + static_cast<std::int64_t>(tokens * token) + more;
            smaller.vram_headroom_bytes = static_cast<std::uint64_t>(static_cast<std::int64_t>(whole.gpu.free_bytes) - needed);
            const infernix::EnginePlan plan = infernix::Engine::plan(smaller);
            std::printf("  %.2f GiB of headroom: %s, %s, a context of %u, planned %.2f GiB %s\n", static_cast<double>(*smaller.vram_headroom_bytes) / (1ULL << 30),
                        plan.fits ? "fits" : "does not fit", resident(plan) ? "experts in VRAM" : "experts in RAM", plan.max_context.value_or(0),
                        static_cast<double>(plan.vram.planned_bytes) / (1ULL << 30), plan.error.c_str());
            return plan;
        };
        int failures                    = 0;
        const infernix::EnginePlan room = with_room(49152, 0);
        failures += check(room.fits && resident(room) && room.max_context.value_or(0) >= 32768, "room for 49,152 tokens keeps the experts in VRAM");
        const infernix::EnginePlan narrow = with_room(8192, 0);
        failures += check(narrow.fits && resident(narrow) && narrow.max_context.value_or(0) >= 32768, "half the prompt chunk makes room before the experts go to RAM");
        const infernix::EnginePlan none = with_room(0, -(std::int64_t{2} << 30));
        failures += check(!resident(none) && (!none.fits || none.max_context.value_or(0) > 32768), "2 GiB less: the experts go to RAM, not the context down to nothing");
        {
            infernix::EngineOptions tight = options;
            tight.head_screens            = false;
            const infernix::EnginePlan plain = infernix::Engine::plan(tight);
            const std::uint64_t needed       = plain.vram.planned_bytes - plain.vram.kv_bytes + static_cast<std::uint64_t>(40000 * token);
            tight.vram_headroom_bytes        = plain.gpu.free_bytes - needed;
            const infernix::EnginePlan without = infernix::Engine::plan(tight);
            tight.head_screens                 = true;
            const infernix::EnginePlan with    = infernix::Engine::plan(tight);
            std::printf("  the copy takes %.2f GiB with room for it; tight: a context of %u without it, %u by default\n",
                        (static_cast<double>(fixed) - static_cast<double>(plain.vram.planned_bytes - plain.vram.kv_bytes)) / (1ULL << 30),
                        without.max_context.value_or(0), with.max_context.value_or(0));
            const double lost = (static_cast<double>(without.max_context.value_or(0)) - static_cast<double>(with.max_context.value_or(0))) * token;
            const double narrower = static_cast<double>(without.vram.workspace_bytes.value_or(0)) - static_cast<double>(with.vram.workspace_bytes.value_or(0)); // half a prompt chunk: some 700 MB
            std::printf("  that is %.0f MB of context, and a workspace smaller by %.0f MB\n", lost / 1e6, narrower / 1e6);
            failures += check(without.fits && resident(without) && with.fits && resident(with) && lost < 100e6 && narrower < 100e6,
                              "a start that fits only without the output head's copy leaves it out, and reads prompts in chunks of the same size");
        }
        std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
