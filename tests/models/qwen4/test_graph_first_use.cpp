// The CUDA graphs a Qwen4 Program leaves to their first use, as the KV top-up holds memory back for them
// (graph_first_use.h; candidates RX-126). Host only. A one-row round verifies chains (drafts or an n-gram copy) up to
// chain_width; a DFlash2 tree widens the io (max_width) for its own forwards only, so no chain verify or commit of a
// width past chain_width can ever be instantiated.

#include "models/qwen4/program/graph_first_use.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace {

int failures = 0;

void expect_eq(std::uint32_t got, std::uint32_t want, const std::string& what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %u graphs, want %u\n", what.c_str(), got, want);
        ++failures;
    }
}

} // namespace

int main() {
    using infernix::models::qwen4::first_use_graphs;
    using infernix::models::qwen4::FirstUseRounds;
    // Resident Dense8, seven DFlash2 drafts (a one-row round captured at startup through width 8), a two-path tree of
    // 16 nodes: the io's widest round is 16 columns. The n-gram copy limit sets the chains' widest: 1 + max(7, limit).
    for (const auto& [limit, want] : {std::pair{0, 0U}, std::pair{7, 0U}, std::pair{9, 4U}, std::pair{15, 16U}}) {
        const std::int32_t chain = 1 + (limit > 7 ? limit : 7);
        expect_eq(first_use_graphs({.drafter_width = 8, .chain_width = chain, .max_width = 16}), want,
                  "DFlash2 tree, n-gram limit " + std::to_string(limit));
    }
    // Without a tree the io is the chains' width: copies past the drafter's are left, verify and commit each.
    expect_eq(first_use_graphs({.drafter_width = 8, .chain_width = 16, .max_width = 16}), 16U, "copies to 16, no tree");
    // The screened head's forward for the widths it covers, MTP's catch-up and DFlash2's context beside MTP per width.
    expect_eq(first_use_graphs({.drafter_width = 4, .chain_width = 8, .max_width = 8, .screened = true,
                                .screened_columns = 6, .mtp = true, .dflash2 = true}),
              4U * 4U + 2U, "MTP with DFlash2 and a screened head to 6 columns");
    // No drafter: the startup capture takes every one-row width itself.
    expect_eq(first_use_graphs({.drafter_width = 8, .chain_width = 8, .max_width = 8}), 0U, "no drafter");
    // Which rounds those are: the log warns of any other shape that a round captures.
    using infernix::models::qwen4::left_to_first_use;
    const FirstUseRounds copies{.drafter_width = 5, .chain_width = 16, .max_width = 32};
    for (std::int32_t rows = 1; rows <= 3; ++rows) {
        for (std::int32_t width = 1; width <= 32; ++width) {
            if (left_to_first_use(copies, rows, width) != (rows == 1 && width >= 6 && width <= 16)) {
                std::fprintf(stderr, "FAIL: %d x %d is judged wrongly\n", rows, width);
                ++failures;
            }
        }
    }
    if (failures != 0) { return 1; }
    std::printf("qwen4 graph first-use counts OK\n");
    return 0;
}
