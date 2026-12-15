#pragma once

// A replay's prefill calls over [frontier, target) (design §19.3.13): the uninterrupted request ran its generated
// control spans (a canonical reasoning close, committed or forced) as separate passes, so the replay ends a call at
// each recorded split (Lane::splits) the range covers, which gives the recovered state the same decomposition.

#include "models/qwen4/program/prefix/call_plan.h"

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::qwen4::detail {

// `splits` ascending ledger positions. Those at or outside the range cut nothing and are skipped.
[[nodiscard]] inline prefix::CallPlan plan_replay_calls(std::uint32_t frontier, std::uint32_t target, std::uint32_t chunk,
                                                        std::span<const std::uint32_t> splits,
                                                        const prefix::CallCost& cost) {
    std::vector<runtime::prefix_cache::PlannedTap> cuts;
    for (const std::uint32_t split : splits) {
        if (split > frontier && split < target) {
            cuts.push_back({.position  = split,
                            .placement = runtime::prefix_cache::TapPlacement::Exact,
                            .boundary  = true}); // a boundary tap is always kept
        }
    }
    return prefix::plan_calls(frontier, target, chunk, cuts, cost);
}

} // namespace infernix::models::qwen4::detail
