#pragma once

// The padding of a round of several rows (ProgramImpl::decode_dspark_rows). Host only.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::inkling2 {

// A call verifies `columns` columns whatever its rows were dealt. `width` holds each row's own (its pending input and its drafts); what they leave open is
// dealt to the rows in order, up to `most` columns a row and none to a row in `fixed` (a rider: every column it has is sampled and counted). Returns the
// columns that no row could take: 0 wherever most x rows >= columns and no row is fixed.
//
// `most` is what every row has KV pages for (ProgramImpl::round_positions): a drafting round's block of kDSparkBlock positions, or the 1 + steps a round of
// n-gram copies without a drafter may write. A row padded past it crosses into a page that its unit has not reserved.
inline std::int32_t pad_rows(std::span<std::int32_t> width, std::span<const bool> fixed, std::int32_t columns, std::int32_t most) noexcept {
    for (const std::int32_t w : width) { columns -= w; }
    for (std::size_t row = 0; row < width.size() && columns > 0; ++row) {
        if (fixed[row]) { continue; }
        const std::int32_t pad = std::clamp(most - width[row], 0, columns);
        width[row] += pad;
        columns -= pad;
    }
    return columns;
}

} // namespace infernix::models::inkling2
