#pragma once

// How several lanes' last prompt tokens lie in one call. The trunk takes a call as rows of one width, and lets several rows go on in
// one lane: their keys and values are in the lane's history before any of them reads it. A lane's tokens so take as many short
// rows as they fill, and only its last row is padded; one row a lane pads every lane to the longest one.

#include "models/muse_glimmer/execution/target_attention_mma.h"
#include "models/muse_glimmer/execution/trunk.h"
#include "models/muse_glimmer/program/transactions.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace infernix::models::muse_glimmer {

struct PromptTail {
    std::uint32_t first = 0, count = 0; // a lane's tokens [first, first + count)
};

struct PromptGroup {
    struct LaneRows {
        std::uint32_t column = 0, rows = 0, base = 0; // its first column of the call, its rows, and its first column's position
        [[nodiscard]] std::uint32_t at(std::uint32_t position) const noexcept { return column + position - base; }
    };
    std::uint32_t width = 0, rows = 0; // no rows: the lanes share no call
    bool aligned = false;              // every base is a multiple of kPositions
    std::array<LaneRows, kMaxLanes> lanes{};

    static constexpr std::uint32_t kPositions = 4; // of one attention block: a row that starts within one takes a block more
    static constexpr std::uint32_t kFreshColumns = 256; // the most tokens a lane brings; past them its own call is as fast a token

    [[nodiscard]] std::uint32_t columns() const noexcept { return width * rows; }

    // Whether a lane may bring `count` tokens from `first` on. Past the ring's spare rows a call would overwrite history its first
    // rows read, unless the ring has not wrapped by its end.
    [[nodiscard]] static constexpr bool takes(std::uint32_t first, std::uint32_t count) noexcept {
        return count != 0 && (count <= kRingSpareRows || (count <= kFreshColumns && first + count <= kTargetRingSlots));
    }

    // The call of the fewest columns, of at most `most`, none at or past position `context`.
    [[nodiscard]] static PromptGroup of(std::span<const PromptTail> tails, std::uint32_t most, std::uint32_t context) {
        PromptGroup best;
        if (tails.empty() || tails.size() > kMaxLanes) { return best; }
        std::uint32_t widest = 0, last = 0;
        for (const PromptTail& t : tails) {
            if (!takes(t.first, t.count)) { return best; }
            widest = std::max(widest, t.count), last = std::max(last, t.first);
        }
        const auto count = static_cast<std::uint32_t>(tails.size());
        if (widest <= kRingSpareRows && widest * count <= most && last + widest <= context) {
            best = {.width = widest, .rows = count};
            for (std::uint32_t r = 0; r < count; ++r) { best.lanes[r] = {r * widest, 1, tails[r].first}; }
        }
        for (std::uint32_t width = kPositions; width <= kRingSpareRows; width *= 2) {
            PromptGroup next{.width = width, .aligned = true};
            bool fits = true;
            for (std::uint32_t r = 0; r < count; ++r) {
                const std::uint32_t base = tails[r].first / kPositions * kPositions, end = tails[r].first + tails[r].count;
                const std::uint32_t rows = (end - base + width - 1) / width;
                next.lanes[r]            = {next.rows * width, rows, base};
                next.rows += rows;
                fits = fits && base + rows * width <= context;
            }
            if (next.rows > CallWords::kLaneWords) { continue; }
            // Wider rows only pad more.
            return fits && next.columns() <= most && (best.rows == 0 || next.columns() <= best.columns()) ? next : best;
        }
        return best;
    }
};

} // namespace infernix::models::muse_glimmer
