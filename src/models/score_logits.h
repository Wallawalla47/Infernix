#pragma once

// RX-306: the host side of ScoreResult::logits. The Engine validates ScoreOptions::logits_positions up front (strictly
// ascending scored positions, each inside the scored range, at most kMaximumScoreLogitPositions), so the result holds
// exactly positions x vocabulary FP32 words: the Programs size it once, before they bind a lane, and fill it through a
// monotonic cursor, one copy per selected column, in the order the tiles complete.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models {

// The FP32 words of `rows` selected rows of `vocabulary` values: the product, refused rather than wrapped.
[[nodiscard]] inline std::size_t score_logits_words(std::size_t rows, std::size_t vocabulary) {
    if (vocabulary != 0 && rows > std::numeric_limits<std::size_t>::max() / sizeof(float) / vocabulary) {
        throw std::length_error("the selected logits rows overflow the result's size");
    }
    return rows * vocabulary;
}

// One selected column of a tile, in the result's row `row`.
struct ScoreLogitsRun {
    std::size_t column = 0;
    std::size_t count  = 1;
    std::size_t row    = 0;
};

// The selection walked tile by tile. A tile covers the scored positions [done, done + columns); tiles come in
// ascending order and never overlap, so the cursor only moves forward.
class ScoreLogitsCursor {
public:
    explicit ScoreLogitsCursor(std::span<const std::uint32_t> positions) noexcept : positions_(positions) {}

    // `runs` becomes the selected positions of the tile: one entry per selected column.
    void tile(std::size_t done, std::size_t columns, std::vector<ScoreLogitsRun>& runs) {
        runs.clear();
        const std::size_t end = done + columns;
        while (next_ < positions_.size() && positions_[next_] < end) {
            const std::size_t position = positions_[next_];
            if (position < done) { throw std::logic_error("score logits positions are not ascending across tiles"); }
            runs.push_back(ScoreLogitsRun{.column = position - done, .count = 1, .row = next_});
            ++next_;
        }
    }
    // The selected rows taken so far.
    [[nodiscard]] std::size_t taken() const noexcept { return next_; }

private:
    std::span<const std::uint32_t> positions_;
    std::size_t next_ = 0;
};

} // namespace infernix::models
