#pragma once

// Whether an artifact's routed experts stay resident in VRAM under these options (Qwen4-35B-A3B on a 32 GB card): the
// Engine's plan then has no expert cache, so the offloaded experts' machinery (cache frames, staging slots, forked
// expert calls, layer walks, the CPU miss service, KV growth from frames) does not exist and the real tests that
// exercise it skip. Qwen3.8-Flash-Next never keeps them there: a plan made while the model of an earlier case still holds the VRAM
// shows no expert cache either, and two cases of its groups skipped for that (2026-12-25).

#include "infernix/engine.h"

namespace infernix::test {

[[nodiscard]] inline bool resident_experts(EngineOptions options) {
    const EnginePlan plan = Engine::plan(std::move(options));
    return plan.architecture == "Qwen4MoeForCausalLM" && plan.vram.expert_frames.value_or(0) == 0 && plan.vram.expert_cache_bytes.value_or(0) == 0;
}

} // namespace infernix::test
