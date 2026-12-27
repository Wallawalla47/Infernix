#pragma once

// The CUDA graphs a Qwen4 Program's startup capture (graph_set.cpp capture_graph_set) leaves to their first use, whose
// device memory the KV top-up holds back (elastic_kv.cpp top_up_kv, 4 MiB each). Pure: no device state.

#include <algorithm>
#include <cstdint>

namespace infernix::models::qwen4 {

struct FirstUseRounds {
    std::int32_t drafter_width = 1; // a one-row round's widest drafter round (1 + its drafts; 1 without a drafter)
    std::int32_t chain_width   = 1; // every chain's and n-gram copy's widest round (DeviceLayout::chain_width)
    std::int32_t max_width     = 1; // the io's widest round: a DFlash2 tree's paths together may widen it past chains
    bool screened              = false; // the screened head's verify rounds, up to screened_columns columns
    std::int32_t screened_columns = 0;
    bool mtp     = false; // an MTP catch-up per width
    bool dflash2 = false; // with MTP, DFlash2's context per width
};

// A one-row round's n-gram copy widths past its drafter's (those the startup capture leaves), each with its
// verification forward, its commit, the screened forward where it fits and the drafters' catch-up. Copies are chains,
// so they stop at chain_width: a DFlash2 tree's wider rounds are its tree forwards, captured at startup, and never a
// chain's verify or commit (RX-126, 2026-12-14: counting to max_width held back 64 MiB of KV for widths 9-16 that
// cannot run).
[[nodiscard]] constexpr std::uint32_t first_use_graphs(const FirstUseRounds& r) noexcept {
    std::uint32_t n           = 0;
    const std::int32_t widest = std::min(r.chain_width, r.max_width);
    for (std::int32_t W = r.drafter_width + 1; W <= widest; ++W) {
        n += 2U; // verify, commit
        if (r.screened && W <= r.screened_columns) { ++n; }
        if (r.mtp) { ++n; }
        if (r.mtp && r.dflash2) { ++n; }
    }
    return n;
}

// Whether a round of `rows` x `width` is one of those: its graphs are captured at their first use by design.
[[nodiscard]] constexpr bool left_to_first_use(const FirstUseRounds& r, std::int32_t rows, std::int32_t width) noexcept {
    return rows == 1 && width > r.drafter_width && width <= std::min(r.chain_width, r.max_width);
}

} // namespace infernix::models::qwen4
