// Packed rounds' policy (src/models/qwen4/program/packed_round.h), host only:
//   1. the division of n drafts among the requests against every division there is, for offers of any shape;
//   2. the round chosen against every size and division, a plain round among them; a size is open only where the requests have room for
//      its padding, and a widened choice takes the next size that brings a further draft;
//   3. the columns: every request its anchor and drafts, no request past its room, the padding on the shortest ones;
//   4. the size tables: ascending, above the number of requests, within a call's columns.

#include "models/qwen4/program/packed_round.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix::models::qwen4;

void require(bool condition, const std::string& what) {
    if (!condition) { throw std::runtime_error(what); }
}

bool close(double a, double b) { return std::fabs(a - b) <= 1e-9 * (1.0 + std::fabs(a)); }

// Offers of random shape: a request's tokens never fall with its drafts, but they may stand still and then jump (a copy that overtakes
// the drafter's drafts), so the best division is not the greedy one.
std::vector<PackedOffer> random_offers(std::mt19937& rng, std::int32_t rows) {
    std::uniform_real_distribution<double> gain(0.0, 1.0);
    std::vector<PackedOffer> out(static_cast<std::size_t>(rows));
    for (PackedOffer& offer : out) {
        offer.drafts    = static_cast<std::int32_t>(rng() % 8);
        offer.tokens[0] = 1.0;
        for (std::int32_t k = 1; k <= offer.drafts; ++k) {
            const double step = rng() % 3 == 0 ? 0.0 : gain(rng);
            offer.tokens[static_cast<std::size_t>(k)] = offer.tokens[static_cast<std::size_t>(k - 1)] + step;
        }
        offer.room = 1 + offer.drafts + static_cast<std::int32_t>(rng() % 6);
    }
    return out;
}

double tokens_of(std::span<const PackedOffer> offers, std::span<const std::int32_t> drafts) {
    double sum = 0.0;
    for (std::size_t b = 0; b < offers.size(); ++b) { sum += offers[b].tokens[static_cast<std::size_t>(drafts[b])]; }
    return sum;
}

// The most tokens any division of exactly n drafts brings; below 0 where the offers do not hold as many.
double exhaustive(std::span<const PackedOffer> offers, std::int32_t n) {
    if (offers.empty()) { return n == 0 ? 0.0 : -1e9; }
    double best = -1e9;
    for (std::int32_t k = 0; k <= std::min(n, offers.front().drafts); ++k) {
        best = std::max(best, offers.front().tokens[static_cast<std::size_t>(k)] + exhaustive(offers.subspan(1), n - k));
    }
    return best;
}

void divisions() {
    std::mt19937 rng(1621);
    for (int trial = 0; trial < 400; ++trial) {
        const auto rows                       = static_cast<std::int32_t>(2 + rng() % 4);
        const std::vector<PackedOffer> offers = random_offers(rng, rows);
        const PackedTable table(offers);
        std::int32_t held = 0;
        for (const PackedOffer& offer : offers) { held += offer.drafts; }
        require(table.most == std::min(held, kPackedColumns), "the table holds every draft there is, up to a call's columns");
        for (std::int32_t n = 0; n <= table.most; ++n) {
            const double best = exhaustive(offers, n);
            require(close(table.best[static_cast<std::size_t>(n)], best),
                    "trial " + std::to_string(trial) + ", " + std::to_string(n) + " drafts: " +
                        std::to_string(table.best[static_cast<std::size_t>(n)]) + " tokens, the best division has " + std::to_string(best));
            std::array<std::int32_t, kPackedRows> drafts{};
            const std::span<std::int32_t> own(drafts.data(), offers.size());
            table.divide(n, own);
            std::int32_t sum = 0;
            for (std::size_t b = 0; b < offers.size(); ++b) {
                require(own[b] >= 0 && own[b] <= offers[b].drafts, "a request takes only drafts it offers");
                sum += own[b];
            }
            require(sum == n && close(tokens_of(offers, own), best), "the division brings the tokens the table promises");
        }
    }
}

void choices() {
    std::mt19937 rng(1622);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    int plain_rounds = 0, packed_rounds = 0, widened = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const auto rows                       = static_cast<std::int32_t>(2 + rng() % 4);
        const std::vector<PackedOffer> offers = random_offers(rng, rows);
        const double plain = 1.0 + 0.15 * unit(rng), base = 1.0 + 0.3 * unit(rng), column = 0.02 + 0.12 * unit(rng);
        const auto cost = [&](std::int32_t columns) { return base + column * static_cast<double>(columns - rows); };
        const std::span<const std::int32_t> sizes = packed_sizes(rows);
        const PackedChoice choice                 = choose_packed_round(offers, sizes, plain, cost);
        std::int32_t held = 0, room = 0;
        for (const PackedOffer& offer : offers) { held += offer.drafts, room += offer.room; }
        double best = static_cast<double>(rows) / plain, best_packed = 0.0;
        for (const std::int32_t size : sizes) {
            if (size > room || held == 0) { continue; }
            const double score = exhaustive(offers, std::min(size - rows, held)) / cost(size);
            best               = std::max(best, score);
            best_packed        = std::max(best_packed, score);
        }
        require(close(choice.score, best) && close(choice.best, best_packed),
                "trial " + std::to_string(trial) + ": the choice scores " + std::to_string(choice.score) + ", the best round " + std::to_string(best));
        if (choice.columns == 0) {
            ++plain_rounds;
        } else {
            ++packed_rounds;
            const std::span<const std::int32_t> drafts(choice.drafts.data(), offers.size());
            require(std::find(sizes.begin(), sizes.end(), choice.columns) != sizes.end(), "the choice is one of the sizes");
            require(close(tokens_of(offers, drafts) / cost(choice.columns), choice.score), "its drafts bring its score");
            const RoundColumns round = packed_columns(offers, choice);
            require(round.packed() && round.rows == rows && round.columns() == choice.columns, "the columns fill the size");
            std::int32_t longest_padded = 0, shortest_open = kPackedColumns;
            for (std::int32_t b = 0; b < rows; ++b) {
                const auto at = static_cast<std::size_t>(b);
                require(round.count(b) >= 1 + drafts[at] && round.count(b) <= offers[at].room, "a request's columns hold its drafts, within its room");
                if (round.count(b) > 1 + drafts[at]) { longest_padded = std::max(longest_padded, round.count(b)); }
                if (round.count(b) < offers[at].room) { shortest_open = std::min(shortest_open, round.count(b)); }
            }
            require(longest_padded <= shortest_open + 1, "the padding goes to the shortest requests with room");
        }
        // The widened choice: the next size with a further draft, or the same round where there is none.
        const PackedChoice wider = choose_packed_round(offers, sizes, plain, cost, true);
        std::int32_t next        = choice.columns;
        for (const std::int32_t size : sizes) {
            if (size > std::max(choice.columns, rows) && size <= room && held > 0) {
                if (choice.columns == 0 || std::min(size - rows, held) > std::min(choice.columns - rows, held)) { next = size; }
                break;
            }
        }
        require(wider.columns == next && close(wider.score, choice.score), "trial " + std::to_string(trial) + ": the widened size");
        widened += next != choice.columns ? 1 : 0;
    }
    require(plain_rounds > 30 && packed_rounds > 200 && widened > 100, "the trials hold every kind of round");
}

void sure_and_unsure() {
    // One request the drafter is sure of and one it is not: a rectangle of 2 x 4 pads the second, a packed round gives it to the first.
    std::array<PackedOffer, 2> offers{};
    for (std::int32_t k = 1; k <= 7; ++k) {
        const auto at          = static_cast<std::size_t>(k);
        offers[0].tokens[at] = offers[0].tokens[at - 1] + std::pow(0.95, k);
        offers[1].tokens[at] = offers[1].tokens[at - 1] + std::pow(0.2, k);
    }
    offers[0].drafts = offers[1].drafts = 7;
    offers[0].room = offers[1].room = 15;
    const PackedChoice choice = choose_packed_round(offers, packed_sizes(2), 1.1, [](std::int32_t c) { return 1.0 + 0.05 * c; });
    require(choice.columns == 8 && choice.drafts[0] == 6 && choice.drafts[1] == 0,
            "sure and unsure: " + std::to_string(choice.columns) + " columns, " + std::to_string(choice.drafts[0]) + " and " +
                std::to_string(choice.drafts[1]) + " drafts");
    const RoundColumns round = packed_columns(offers, choice);
    require(round.count(0) == 7 && round.count(1) == 1 && round.begin(1) == 7, "their columns follow each other");
    // A request at the end of its pages takes no padding.
    offers[1].drafts = 0, offers[1].room = 1;
    offers[0].drafts = 1, offers[0].room = 2;
    require(choose_packed_round(offers, packed_sizes(2), 1.1, [](std::int32_t) { return 0.1; }).columns == 0,
            "no size is open to two requests with three columns between them");
}

void sizes() {
    for (std::int32_t rows = 2; rows <= kPackedRows; ++rows) {
        const std::span<const std::int32_t> all = packed_sizes(rows);
        require(!all.empty() && all.back() == kPackedColumns && all.front() > rows, "sizes of " + std::to_string(rows) + " requests");
        require(std::adjacent_find(all.begin(), all.end(), std::greater_equal<>()) == all.end(), "the sizes ascend");
        require(packed_proposal_drafts(rows) >= 1 && packed_proposal_drafts(rows) <= 7, "a proposal drafts one to seven tokens");
    }
    require(packed_sizes(1).empty() && packed_sizes(9).empty(), "one request, or nine, take no packed round");
    require(packed_sizes(2).front() == 4 && packed_sizes(3).front() == 6 && packed_sizes(5).front() == 8 && packed_sizes(6).front() == 12 &&
                packed_sizes(7).front() == 16,
            "the first size by requests");
}

void columns() {
    const RoundColumns grid = RoundColumns::rectangle(3, 4);
    require(!grid.packed() && grid.columns() == 12 && grid.begin(2) == 8 && grid.count(1) == 4, "a rectangle");
    const std::array<std::int32_t, 3> counts{5, 1, 2};
    const RoundColumns round = RoundColumns::pack(counts);
    require(round.packed() && round.columns() == 8 && round.begin(1) == 5 && round.begin(2) == 6 && round.count(2) == 2, "a packed round");
    const auto refused = [](const std::function<void()>& make) {
        try {
            make();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(refused([] { (void)RoundColumns::rectangle(9, 1); }) && refused([] { (void)RoundColumns::rectangle(1, 0); }), "no such rectangle");
    const std::array<std::int32_t, 2> empty{3, 0};
    require(refused([&] { (void)RoundColumns::pack(empty); }), "every request has a column");
    std::array<PackedOffer, 2> offers{};
    offers[0].drafts = 3, offers[0].room = 3;
    require(refused([&] { (void)choose_packed_round(offers, packed_sizes(2), 1.0, [](std::int32_t) { return 1.0; }); }), "drafts past the room");
}

} // namespace

int main() {
    try {
        divisions();
        choices();
        sure_and_unsure();
        sizes();
        columns();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "packed round test: %s\n", error.what());
        return 1;
    }
    std::printf("packed round test: ok\n");
    return 0;
}
