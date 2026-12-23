#pragma once

// A request whose prompt begins as another lane's while that lane still computes it: whether it waits for a snapshot where
// the two part instead of computing the shared part again (hybrid-prefix-cache-spec §12.2; an agent's sub-tasks started
// together over one system prompt). The Program returns no sources for a waiting request, and the Engine asks again at each
// of the lane's prompt calls. Neither request's tokens change: a snapshot holds the state its own positions computed.

#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::runtime::prefix_cache {

// A prompt as the cache keys it: its tokens, and each full block's lookup hash and extra key (empty: every key 0).
struct PromptKeys {
    std::span<const TokenId> tokens;
    std::span<const std::uint64_t> hashes, extras;
};

// A lane that still computes its prompt.
struct SiblingPrompt {
    PromptKeys keys;
    std::uint32_t lane     = 0;
    std::uint32_t computed = 0; // its prompt tokens in the state now, the enqueued call's included
    std::uint32_t captured = 0; // its deepest snapshot, taken or resumed from
    std::span<const PlannedTap> taps;
    bool placed = false; // every tap ends a call where it stands, a Flexible one too
};

struct SiblingWait {
    std::uint32_t lane   = 0;
    std::uint32_t target = 0; // the snapshot to wait for (tap_for_sibling)
};

// What a wait costs beside the shared part's prompt time.
struct SiblingPrices {
    double limit_seconds    = 0.0; // the longest wait (0: none)
    double split_seconds    = 0.0; // a prompt call ended early, past the cost model's call
    double snapshot_seconds = 0.0; // a snapshot's way to the Host and back
};

// Fewer shared tokens than this are computed again: a group of short prompts runs as one call.
inline constexpr std::uint32_t kMinimumSiblingTokens = 256;

// The deepest wait worth making, or none. `reuse`: the tokens the cache serves the request now. `successors`: a snapshot
// may not end on a block boundary, so it lies one token before. `legal(lane, p)`: whether both prompts can resume at p and the
// store would take the lane's snapshot there.
template <class Legal>
[[nodiscard]] std::optional<SiblingWait> sibling_wait(const PromptKeys& prompt, std::uint32_t reuse,
                                                      std::span<const SiblingPrompt> lanes, const CacheCostModel& cost,
                                                      const SiblingPrices& prices, bool successors, Legal&& legal) {
    std::optional<SiblingWait> best;
    if (prices.limit_seconds <= 0.0 || prompt.tokens.size() < 2) { return best; }
    const auto extra = [](const PromptKeys& keys, std::size_t i) { return i < keys.extras.size() ? keys.extras[i] : 0U; };
    // The request's own prompt time when it starts from a snapshot at `at`.
    const auto own = [&, end = static_cast<std::uint32_t>(prompt.tokens.size())](std::uint32_t at) { return cost.prefill_seconds(at, end - at); };
    for (const SiblingPrompt& lane : lanes) {
        if (lane.keys.tokens.empty()) { continue; }
        // Both keep a token of their own to compute.
        const std::size_t limit = std::min(prompt.tokens.size(), lane.keys.tokens.size()) - 1U;
        const auto equal        = static_cast<std::size_t>(
            std::mismatch(prompt.tokens.begin(), prompt.tokens.begin() + static_cast<std::ptrdiff_t>(limit), lane.keys.tokens.begin()).first -
            prompt.tokens.begin());
        const std::size_t whole = std::min({equal / kBlockTokens, prompt.hashes.size(), lane.keys.hashes.size()});
        std::size_t blocks      = 0;
        while (blocks < whole && prompt.hashes[blocks] == lane.keys.hashes[blocks] && extra(prompt, blocks) == extra(lane.keys, blocks)) {
            ++blocks;
        }
        if (blocks == 0) { continue; }
        const auto shared = static_cast<std::uint32_t>(blocks * kBlockTokens) - (successors ? 1U : 0U);
        const auto end    = static_cast<std::uint32_t>(lane.keys.tokens.size());
        if (shared < reuse + kMinimumSiblingTokens || shared <= lane.computed) { continue; }
        // A tap there ends a call of the lane's early: what its narrower side adds.
        const double cut     = cost.call_seconds(std::min(shared - lane.computed, end - shared)) + prices.split_seconds;
        double split         = cut;
        std::uint32_t target = shared;
        for (const PlannedTap& tap : lane.taps) {
            if (tap.position > shared) { break; }
            if ((!lane.placed && tap.placement != TapPlacement::Exact) || tap.position <= lane.computed ||
                tap.position < reuse + kMinimumSiblingTokens) {
                continue;
            }
            // Planned already, the deepest first: it serves unless the tokens behind it cost the request more than another
            // cut costs the lane.
            if (tap.position == shared || own(tap.position) - own(shared) <= cut) {
                target = tap.position;
                split  = 0.0;
            }
        }
        if (target <= lane.captured || !legal(lane, target)) { continue; }
        const double saved = own(reuse) - own(target) - prices.snapshot_seconds;
        // Twice: other lanes' decode rounds run between the lane's calls.
        const double waits = 2.0 * cost.prefill_seconds(lane.computed, target - lane.computed);
        if (saved > split && waits <= prices.limit_seconds && (!best || target > best->target)) { best = SiblingWait{lane.lane, target}; }
    }
    return best;
}

// Makes `target` a snapshot of the lane's prompt: a boundary, which neither conversation's later snapshots replace.
inline void tap_for_sibling(std::vector<PlannedTap>& taps, std::uint32_t target) {
    const auto at = std::lower_bound(taps.begin(), taps.end(), target,
                                     [](const PlannedTap& tap, std::uint32_t position) { return tap.position < position; });
    if (at != taps.end() && at->position == target) {
        at->placement = TapPlacement::Exact;
        at->boundary  = true;
        return;
    }
    taps.insert(at, PlannedTap{.position = target, .placement = TapPlacement::Exact, .boundary = true});
}

} // namespace infernix::runtime::prefix_cache
