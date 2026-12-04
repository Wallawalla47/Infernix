#pragma once

// Whether an artifact's routed experts stay resident in VRAM under these options (Qwen4-35B-A3B on a 32 GB card): the
// Engine's plan then has no expert cache, so the offloaded experts' machinery (cache frames, staging slots, forked
// expert calls, layer walks, the CPU miss service, KV growth from frames) does not exist and the real tests that
// exercise it skip.

#include "infernix/engine.h"

namespace infernix::test {

[[nodiscard]] inline bool resident_experts(EngineOptions options) {
    const EnginePlan plan = Engine::plan(std::move(options));
    return plan.vram.expert_frames.value_or(0) == 0 && plan.vram.expert_cache_bytes.value_or(0) == 0;
}

} // namespace infernix::test
