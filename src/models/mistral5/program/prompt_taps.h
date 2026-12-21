#pragma once

// Where a prompt's snapshots fall between its calls. A call that ends early for a snapshot reads
// most of the same experts again in the next one, so only the taps a later prompt is expected to resume from end a call.

#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::mistral5 {

struct PlacedTaps {
    std::vector<runtime::prefix_cache::PlannedTap> taps; // in order: each ends a call
    std::uint32_t moved = 0, dropped = 0;                // optional taps served at another call's end, or by none
};

// `planned`: plan_taps' result in order, every position legal. The prompt runs from `from` in calls of at most `chunk`.
// Taps placed Exact stay, and so does the prompt's tail (its last two positions: the next turn resumes there, and what
// follows it is one short call). A Flexible tap is taken at the end of the call that reaches it, or before the last long
// call when it lies in that one, where such an end exists: one snapshot a call end. `successors`: a snapshot may not end
// on a page boundary (its draft row there is not written yet), so such a call ends one token sooner. `legal(p)`:
// whether a prompt can resume at p.
template <class Legal>
[[nodiscard]] PlacedTaps place_taps(std::span<const runtime::prefix_cache::PlannedTap> planned, std::uint32_t from,
                                    std::uint32_t prompt, std::uint32_t chunk, bool successors, Legal&& legal) {
    namespace pc = runtime::prefix_cache;
    PlacedTaps out;
    const auto exact = [&](const pc::PlannedTap& tap) {
        return tap.placement == pc::TapPlacement::Exact || tap.boundary || tap.forward || tap.position + 2 >= prompt;
    };
    std::vector<std::uint32_t> optional;
    std::vector<pc::PlannedTap> fixed;
    for (const auto& tap : planned) {
        if (tap.position <= from || tap.position >= prompt) { continue; }
        if (exact(tap)) { fixed.push_back(tap); }
        else { optional.push_back(tap.position); }
    }
    std::size_t next = 0, wanted = 0; // the fixed tap and the optional one ahead
    for (std::uint32_t at = from; at < prompt && chunk > 1;) {
        const std::uint32_t stop = next < fixed.size() ? fixed[next].position : prompt;
        std::uint32_t end = std::min(stop, prompt - at > chunk ? at + chunk : prompt);
        const auto reached = [&](std::uint32_t limit) {
            std::size_t n = wanted;
            while (n < optional.size() && optional[n] <= limit) { ++n; }
            return n;
        };
        if (end == stop) {
            // This call ends at a tap, or with the prompt.
            const auto passed = static_cast<std::uint32_t>(reached(end) - wanted);
            wanted += passed;
            if (next < fixed.size()) {
                out.taps.push_back(fixed[next++]);
                out.moved += passed;
            } else {
                out.dropped += passed;
            }
            at = end;
            continue;
        }
        // A call the chunk ends. The next is the last long one when it reaches the next stop.
        const bool last = stop - end <= chunk;
        const auto served = last ? reached(stop) : reached(end);
        if (served > wanted) {
            std::uint32_t position = end;
            if (successors && position % pc::kBlockTokens == 0) { --position; }
            if (next < fixed.size() && stop < prompt && stop - position < pc::kMinimumTapSeparation) {
                out.moved += static_cast<std::uint32_t>(served - wanted); // the fixed tap just behind serves them
            } else if (position > at && legal(position)) {
                out.taps.push_back({.position = position, .placement = pc::TapPlacement::Flexible});
                out.moved += static_cast<std::uint32_t>(served - wanted);
                end = position;
            } else {
                out.dropped += static_cast<std::uint32_t>(served - wanted);
            }
            wanted = served;
        }
        at = end;
    }
    return out;
}

} // namespace infernix::models::mistral5
