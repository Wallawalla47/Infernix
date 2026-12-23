#pragma once

// The token id, and the limits and defaults every other part and the command lines share. A part of infernix/types.h.

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace infernix {

using TokenId = std::int32_t;

inline constexpr std::uint32_t kMaximumConcurrency               = 8;
inline constexpr std::size_t kMaximumExplicitPromptCacheMarkers  = 4;
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;
// Physical Host memory Infernix leaves free for the OS and other programs after its weights, experts,
// n-gram table and caches, when --ram-free-mib is not given: 4 GiB since 2026-11-13 (the owner's choice, once the RAM
// plans counted the CUDA kernel images, 4.5 GiB they had missed, so that the 8 GiB reserve of before actually stayed
// free); 8 GiB from 2026-10-26 (with 2 GiB a desktop paged once Qwen3.8-Flash-Next's experts and n-gram table took the
// rest, which the missed images made 2.4-3.8 GiB less than planned).
inline constexpr std::uint64_t kDefaultRamFreeBytes = 4ULL << 30;
// Prompt-attention split workspace when --prefill-split-workspace-mib is not given.
inline constexpr std::uint32_t kDefaultPrefillSplitWorkspaceMiB = 256;
inline constexpr std::uint32_t kMaximumPrefillSplitWorkspaceMiB = 16384;
// Pinned Host slab pool of a Qwen3.5 Program planned without the Engine and without a size (tests and
// tools that build a Program directly). The Engine always resolves the size (ContextCacheOptions).
inline constexpr std::size_t kDefaultHybridHostCacheBytes = 8ULL << 30;
// How long the prefix cache holds a conversation's state after a reply ending in a tool call,
// when --cache-tool-hold-secs is not given (Qwen3.5): longer than most tools take to run.
inline constexpr std::chrono::milliseconds kDefaultToolCallHold{30'000};
// How long the Engine must have been idle before it prefills a finished turn's history for the
// conversation's next request, when --cache-next-turn-ms is not given (TensorFold's measured
// quiet period: a request sent the moment a reply ended was not delayed).
inline constexpr std::chrono::milliseconds kDefaultNextTurnPrefillQuiet{150};

} // namespace infernix
