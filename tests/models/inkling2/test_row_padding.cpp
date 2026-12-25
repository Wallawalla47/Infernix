// The padding of Inkling 2's rounds of several rows (models/inkling2/program/row_padding.h; host only): for every deal of drafts that a round of n-gram copies
// without a drafter can make, the padded rows fill the call and none passes the columns its lane has KV pages for (IC-D160: a row was padded to a drafting
// round's eight columns, and past a page boundary the Engine stopped).

#include "models/inkling2/program/row_padding.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <string>

namespace {

constexpr std::int32_t kBlock = 8; // ops::inkling2::kDSparkBlock
constexpr std::size_t kRows   = 4;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    if (failures++ < 20) { std::cerr << "FAIL: " << what << '\n'; }
}

// One round: `own` drafts a row, dealt at K drafts a row of `steps` at most.
void round(const std::array<std::int32_t, kRows>& own, std::size_t n, std::int32_t K, std::int32_t steps, std::int32_t most) {
    std::array<std::int32_t, kRows> width{};
    for (std::size_t b = 0; b < n; ++b) { width[b] = own[b] + 1; }
    const std::array<bool, kRows> fixed{};
    const std::int32_t columns = static_cast<std::int32_t>(n) * (K + 1);
    const std::int32_t left    = infernix::models::inkling2::pad_rows({width.data(), n}, {fixed.data(), n}, columns, most);
    std::string name = "K " + std::to_string(K) + " of " + std::to_string(steps) + ", drafts";
    for (std::size_t b = 0; b < n; ++b) { name += " " + std::to_string(own[b]); }
    check(left == 0 && std::accumulate(width.begin(), width.begin() + n, 0) == columns, name + ": the rows do not fill the call");
    for (std::size_t b = 0; b < n; ++b) {
        check(width[b] >= own[b] + 1, name + ": a row lost a column of its own");
        check(width[b] <= most, name + ": row " + std::to_string(b) + " has " + std::to_string(width[b]) + " columns of the " + std::to_string(most) + " it has pages for");
    }
}

} // namespace

int main() {
    // Every probe of a round of copies alone: K drafts a row at most, each row at most its copy's (0: no copy).
    for (std::int32_t steps = 1; steps < kBlock; ++steps) {
        for (std::int32_t K = 1; K <= steps; ++K) {
            for (std::size_t n = 2; n <= kRows; ++n) {
                std::array<std::int32_t, kRows> own{};
                for (bool more = true; more;) {
                    if (std::accumulate(own.begin(), own.begin() + n, 0) <= static_cast<std::int32_t>(n) * K) {
                        round(own, n, K, steps, 1 + steps); // copies alone
                        round(own, n, K, steps, kBlock);    // beside a drafter
                    }
                    more = false;
                    for (std::size_t b = 0; b < n && !more; ++b) {
                        if (more = own[b] < K; more) {
                            ++own[b];
                        } else {
                            own[b] = 0;
                        }
                    }
                }
            }
        }
    }
    // A rider keeps its one column, and what no other row can take is returned.
    std::array<std::int32_t, 2> width{1, 3};
    const std::array<bool, 2> fixed{true, false};
    check(infernix::models::inkling2::pad_rows(width, fixed, 6, 5) == 0 && width[0] == 1 && width[1] == 5, "a rider was padded");
    width = {1, 3};
    check(infernix::models::inkling2::pad_rows(width, fixed, 8, 5) == 2 && width[0] == 1 && width[1] == 5, "columns that no row could take were lost");
    std::cout << (failures == 0 ? "row padding: ok\n" : "row padding: failed\n");
    return failures == 0 ? 0 : 1;
}
