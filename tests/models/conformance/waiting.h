#pragma once

// Early loading for a waiting request (hybrid-prefix-cache-spec §6.6), on the default route. A prompt's blocks lie only on the Host tier
// once another prompt has taken the KV pool's pages. It is sent again while both lanes are busy: its blocks are back on the device
// before a lane is free, and it then resumes and answers as it does alone.

#include "models/conformance/family_record.h"
#include "models/conformance/reply.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>

namespace infernix::test::conformance {

inline int waiting(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.max_context                                  = 4096;
    options.kv_capacity                                  = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
    Engine engine      = start_engine(std::move(options));
    const Tokens asked = prompt(engine, 1500, 3000);
    (void)generate(engine, asked, 1, true);
    const auto to_host = [&](int salt) { (void)generate(engine, prompt(engine, 3900, salt), 1, true); };
    to_host(4000);
    const RuntimeStats before = engine.runtime_stats();
    const Run alone           = generate(engine, asked, 16, true);
    const RuntimeStats after  = engine.runtime_stats();
    int failures              = check(alone.reused >= 1024 && after.hybrid_host_block_restores > before.hybrid_host_block_restores,
                                      "the prompt's blocks come back from the Host tier (" +
                                          std::to_string(after.hybrid_host_block_restores - before.hybrid_host_block_restores) + ", reused " + std::to_string(alone.reused) + ")");
    to_host(5000);
    const RuntimeStats idle = engine.runtime_stats();
    GenerationHandle left   = engine.submit(engine.prepare_tokens(prompt(engine, 40, 6000)), greedy(400, false));
    GenerationHandle right  = engine.submit(engine.prepare_tokens(prompt(engine, 40, 7000)), greedy(400, false));
    const GenerationResult queued = engine.submit(engine.prepare_tokens(asked), greedy(16, true)).wait();
    (void)left.wait();
    (void)right.wait();
    const RuntimeStats ahead = engine.runtime_stats();
    const std::uint64_t early = ahead.hybrid_prefetched_blocks - idle.hybrid_prefetched_blocks;
    failures += check(early >= 16, "they come back while it waits for a lane (" + std::to_string(early) + " of " +
                                       std::to_string(ahead.hybrid_host_block_restores - idle.hybrid_host_block_restores) + ")");
    return failures + check(queued.reused_prompt_tokens == alone.reused && queued.generated_token_ids == alone.tokens,
                            "it resumes where it did alone, with the same reply (reused " + std::to_string(queued.reused_prompt_tokens) + ")");
}

} // namespace infernix::test::conformance
