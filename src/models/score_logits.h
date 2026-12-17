#pragma once

// RX-306: the host side of ScoreResult::logits. The Engine validates ScoreOptions::logits_positions up front (strictly
// ascending scored positions, each inside the scored range, at most kMaximumScoreLogitPositions), so the result holds
// exactly positions x vocabulary FP32 words: the Programs size it once, before they bind a lane, and fill it through a
// monotonic cursor, one copy per selected column, in the order the tiles complete.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models {

// A logits row's normalizer on the host, in FP64: log p(v) = (v - maximum) - log1p_rest, where the row's sum of
// exp(v - maximum) is 1 + rest, rest the terms beside one occurrence of the maximum. Taking log1p(rest) instead of
// log(1 + rest) keeps a near-certain token's log-probability, -rest, where 1 + rest rounds to 1 and the log to 0
// (DR-613; RX-109 is the same fix on the device scoring route). -infinity entries (masked rows) add nothing.
struct LogNormalizer {
    double maximum    = -std::numeric_limits<double>::infinity();
    double log1p_rest = 0.0;
    [[nodiscard]] double logprob(float value) const noexcept { return (static_cast<double>(value) - maximum) - log1p_rest; }
};

[[nodiscard]] inline LogNormalizer log_normalizer(std::span<const float> row) noexcept {
    LogNormalizer out;
    std::size_t top = 0;
    for (std::size_t i = 0; i < row.size(); ++i) {
        if (static_cast<double>(row[i]) > out.maximum) {
            out.maximum = row[i];
            top         = i;
        }
    }
    double rest = 0.0;
    for (std::size_t i = 0; i < row.size(); ++i) {
        if (i != top) { rest += std::exp(static_cast<double>(row[i]) - out.maximum); }
    }
    out.log1p_rest = std::log1p(rest);
    return out;
}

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
