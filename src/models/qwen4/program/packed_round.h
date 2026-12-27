#pragma once

#include "infernix/ops/packed_rows.h"
#include "core/plan_exceeded.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// Packed rounds (qwen4_35b_a3b-design.md §12.1): a verification of two to eight requests whose call holds only the columns that verify
// something. Each request takes its own number of drafts and its columns follow the previous request's (ops/packed_rows.h), so a
// request the drafter is sure of fills the columns another would have padded. The call's total is one of a few sizes, a captured graph
// each; how they divide among the requests is device data.

namespace infernix::models::qwen4 {

inline constexpr std::int32_t kPackedRows    = 8;
inline constexpr std::int32_t kPackedColumns = 16;
inline constexpr std::int32_t kPackedDrafts  = kPackedColumns - 2; // the most drafts one of two requests can take

// The totals a round of `rows` requests takes, ascending. From 3,560 rounds of 2 to 8 requests with the round times measured on
// Qwen4-35B-A3B (Dense8, INT8 KV, RTX 5090, 2026-12-23): against every total from rows + 1 to 16 these lose at most 0.3 % of the
// expected speed, with fewer graphs than one width a request took.
inline constexpr std::array<std::int32_t, 6> kPackedTotals{4, 6, 8, 12, 16, 0};
inline constexpr std::array<std::int32_t, 3> kPackedTotalsOfThree{6, 12, 16};
[[nodiscard]] constexpr std::span<const std::int32_t> packed_sizes(std::int32_t rows) noexcept {
    constexpr std::size_t kSizes = kPackedTotals.size() - 1;
    if (rows < 2 || rows > kPackedRows) { return {}; }
    if (rows == 3) { return kPackedTotalsOfThree; }
    const std::size_t from = rows == 2 ? 0 : rows <= 5 ? 2 : rows == 6 ? 3 : 4; // 4, 8, 12 or 16 on
    return std::span<const std::int32_t>(kPackedTotals).subspan(from, kSizes - from);
}

// The drafts a request the proposal makes. A causal drafter's first drafts do not depend on their number, so this only weighs a
// proposal column's time (some 7 us) against the chance that the round takes its draft.
[[nodiscard]] constexpr std::int32_t packed_proposal_drafts(std::int32_t rows) noexcept {
    return rows <= 4 ? 7 : rows == 5 ? 6 : rows == 6 ? 5 : rows == 7 ? 4 : 3;
}

// Every so many rounds one takes the next larger total than its choice, so that total's cycles stay current. It loses 6 % of such a round at two
// and three requests, where every eighth round, as with rectangles, would have cost 0.8 %.
inline constexpr std::uint64_t kPackedProbe = 32;

// A round's columns: row b's are [first[b], first[b + 1]) of the call's. A rectangle gives every row `width`; a packed round (width 0)
// each its own number, the anchor first, then its drafts, then padding.
struct RoundColumns {
    std::array<std::int32_t, kPackedRows + 1> first{};
    std::int32_t rows  = 0;
    std::int32_t width = 0;

    [[nodiscard]] static RoundColumns rectangle(std::int32_t rows, std::int32_t width) {
        if (rows < 1 || rows > kPackedRows || width < 1) { throw std::invalid_argument("Qwen4: a round's rectangle is empty"); }
        RoundColumns out;
        out.rows  = rows;
        out.width = width;
        for (std::int32_t b = 0; b <= rows; ++b) { out.first[static_cast<std::size_t>(b)] = b * width; }
        return out;
    }
    [[nodiscard]] static RoundColumns pack(std::span<const std::int32_t> counts) {
        if (counts.empty() || counts.size() > static_cast<std::size_t>(kPackedRows)) {
            throw std::invalid_argument("Qwen4: a packed round holds one to eight requests");
        }
        RoundColumns out;
        out.rows = static_cast<std::int32_t>(counts.size());
        for (std::size_t b = 0; b < counts.size(); ++b) {
            if (counts[b] < 1) { throw std::invalid_argument("Qwen4: a packed round gives every request a column"); }
            out.first[b + 1] = out.first[b] + counts[b];
        }
        return out;
    }

    [[nodiscard]] bool packed() const noexcept { return width == 0; }
    [[nodiscard]] std::int32_t columns() const noexcept { return first[static_cast<std::size_t>(rows)]; }
    [[nodiscard]] std::int32_t begin(std::int32_t b) const noexcept { return first[static_cast<std::size_t>(b)]; }
    [[nodiscard]] std::int32_t count(std::int32_t b) const noexcept { return begin(b + 1) - begin(b); }
};

// What a request offers a packed round: tokens[k], the tokens it is expected to emit with k drafts, for k up to `drafts`, not
// falling with k; `room`, the columns it may take at all (its anchor's among them), which bounds its padding.
struct PackedOffer {
    std::array<double, kPackedDrafts + 1> tokens{1.0};
    std::int32_t drafts = 0;
    std::int32_t room   = 1;
};

struct PackedChoice {
    std::int32_t columns = 0; // the call's total; 0: a plain round
    std::array<std::int32_t, kPackedRows> drafts{};
    double score = 0.0;       // expected tokens per cost
    double best  = 0.0;       // the best packed total's, a plain round's left out (0: no total fits)
};

// The most expected tokens every number of drafts can bring, whatever the shape of the offers: best[n] over n drafts in all, and in
// taken[b][n] the drafts request b has when it and those before it share n. On a tie the request before takes the draft.
struct PackedTable {
    std::array<double, kPackedColumns + 1> best{};
    std::array<std::array<std::int32_t, kPackedColumns + 1>, kPackedRows> taken{};
    std::int32_t most = 0; // the drafts there are to take, at most kPackedColumns

    explicit PackedTable(std::span<const PackedOffer> offers) {
        for (std::size_t b = 0; b < offers.size(); ++b) {
            const PackedOffer& offer = offers[b];
            const std::int32_t reach = std::min(most + offer.drafts, kPackedColumns);
            std::array<double, kPackedColumns + 1> next{};
            for (std::int32_t n = 0; n <= reach; ++n) {
                double top = -1.0;
                for (std::int32_t k = std::max(0, n - most); k <= std::min(n, offer.drafts); ++k) {
                    const double sum = best[static_cast<std::size_t>(n - k)] + offer.tokens[static_cast<std::size_t>(k)];
                    if (sum > top) {
                        top = sum;
                        taken[b][static_cast<std::size_t>(n)] = k;
                    }
                }
                next[static_cast<std::size_t>(n)] = top;
            }
            best = next;
            most = reach;
        }
    }

    // Each request's drafts in the best division of `n`.
    void divide(std::int32_t n, std::span<std::int32_t> drafts) const noexcept {
        for (std::size_t b = drafts.size(); b-- > 0;) {
            drafts[b] = taken[b][static_cast<std::size_t>(n)];
            n -= drafts[b];
        }
    }
};

// The round that promises the most tokens per cost: a plain one (`plain`, the proposal already spent) or one of `sizes`, whose cost
// `cost(total)` gives in the same unit. A total is open only if the requests have room for its padding. `widen` takes the next larger
// open total than the best, which keeps it measured.
template <class Cost>
[[nodiscard]] PackedChoice choose_packed_round(std::span<const PackedOffer> offers, std::span<const std::int32_t> sizes, double plain,
                                               const Cost& cost, bool widen = false) {
    const auto rows = static_cast<std::int32_t>(offers.size());
    if (rows < 1 || rows > kPackedRows) { throw std::invalid_argument("Qwen4: a packed round holds one to eight requests"); }
    std::int32_t room = 0;
    for (const PackedOffer& offer : offers) {
        if (offer.drafts < 0 || offer.drafts > kPackedDrafts || offer.room < 1 + offer.drafts) {
            throw std::invalid_argument("Qwen4: a request offers a packed round more drafts than it has room for");
        }
        room += offer.room;
    }
    const PackedTable table(offers);
    PackedChoice out;
    out.score = table.best[0] / plain;
    const auto open  = [&](std::int32_t total) { return total > rows && total <= room && total <= kPackedColumns; };
    const auto drafts = [&](std::int32_t total) { return std::min(total - rows, table.most); };
    for (const std::int32_t total : sizes) {
        if (!open(total) || table.most == 0) { continue; }
        const double score = table.best[static_cast<std::size_t>(drafts(total))] / cost(total);
        out.best           = std::max(out.best, score);
        if (score > out.score) {
            out.score   = score;
            out.columns = total;
        }
    }
    if (widen && table.most > 0) {
        for (const std::int32_t total : sizes) {
            // Only a total that takes a further draft: more padding measures nothing a round would choose.
            if (total <= std::max(out.columns, rows) || !open(total)) { continue; }
            if (out.columns == 0 || drafts(total) > drafts(out.columns)) { out.columns = total; }
            break;
        }
    }
    if (out.columns != 0) { table.divide(drafts(out.columns), std::span<std::int32_t>(out.drafts.data(), offers.size())); }
    return out;
}

// The chosen round's columns: each request's anchor and drafts, and the padding, one column at a time, to the shortest request with room.
[[nodiscard]] inline RoundColumns packed_columns(std::span<const PackedOffer> offers, const PackedChoice& choice) {
    std::array<std::int32_t, kPackedRows> counts{};
    std::int32_t used = 0;
    for (std::size_t b = 0; b < offers.size(); ++b) {
        counts[b] = 1 + choice.drafts[b];
        used += counts[b];
    }
    for (; used < choice.columns; ++used) {
        std::size_t shortest = offers.size();
        for (std::size_t b = 0; b < offers.size(); ++b) {
            if (counts[b] < offers[b].room && (shortest == offers.size() || counts[b] < counts[shortest])) { shortest = b; }
        }
        if (!within_plan(shortest != offers.size())) { throw PlanExceeded("Qwen4: a packed round has more columns than its requests have room"); }
        ++counts[shortest];
    }
    return RoundColumns::pack(std::span<const std::int32_t>(counts.data(), offers.size()));
}

} // namespace infernix::models::qwen4
