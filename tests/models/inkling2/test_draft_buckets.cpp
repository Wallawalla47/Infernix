// The host shape rule of Inkling 2 DSpark's full-layer launch width (models/inkling2/execution/draft_buckets.h; host
// only): the physical split launch width covers every split the kernels would run. A reference replays the kernels' split
// loop (the keys a split takes, the splits with keys: dspark.cu split_keys, attention_split_kernel's `k0 >= k1` return,
// attention_merge_kernel's `active`) for every anchor position of a 131,072-token context and every logical split count
// of 1-42; the launch width is never below the last non-empty split, never above the logical count, and a bucket of 10,
// 18 or 34 or none.

#include "models/inkling2/execution/draft_buckets.h"

#include <algorithm>
#include <iostream>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix::models::inkling2;
namespace ik = infernix::ops::inkling2;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    if (failures++ < 20) { std::cerr << "FAIL: " << what << '\n'; }
}

// The kernels' own loops, written out: the last split of [0, hi) that holds keys, over `splits` logical splits.
int reference_active(int hi, int splits) {
    const int per_split = (hi + splits - 1) / splits;
    const int per       = std::max(128, (per_split + 31) / 32 * 32); // split_keys
    int active          = 0;
    for (int s = 0; s < splits; ++s) {
        const int k0 = s * per, k1 = std::min(hi, k0 + per);
        if (k0 < k1) { active = s + 1; } // else the split returns at once
    }
    return active;
}

void launch_buckets() {
    const std::set<int> buckets(kFullLaunchBuckets.begin(), kFullLaunchBuckets.end());
    long long narrowed = 0, whole = 0;
    for (int splits = 1; splits <= 42; ++splits) {
        for (int first = 0; first <= 131072; ++first) {
            const int hi     = first + ik::kDSparkBlock;
            const int active = reference_active(hi, splits);
            check(ik::dspark_active_splits(hi, splits) == active,
                  "dspark_active_splits(" + std::to_string(hi) + ", " + std::to_string(splits) + ") = " +
                      std::to_string(ik::dspark_active_splits(hi, splits)) + ", the kernels' " + std::to_string(active));
            const int launch = full_launch_splits(first, splits);
            if (launch == 0) {
                ++whole;
                continue;
            }
            ++narrowed;
            check(launch >= active, "launch " + std::to_string(launch) + " drops active split " + std::to_string(active) +
                                        " (first " + std::to_string(first) + ", splits " + std::to_string(splits) + ")");
            check(launch < splits && buckets.count(launch) == 1, "launch width " + std::to_string(launch) + " is a bucket below splits");
            // The smallest bucket that holds them.
            for (const int b : kFullLaunchBuckets) {
                if (b >= active && b < splits) {
                    check(launch == b, "launch " + std::to_string(launch) + " is not the smallest bucket " + std::to_string(b));
                    break;
                }
            }
        }
    }
    // Named points of the qualification gate: 1K, 2K, 4K (+ the block) narrow the 42-split launch; ~122K does not.
    check(full_launch_splits(1024, 42) == 10, "1K context takes 10 splits");
    check(full_launch_splits(2048, 42) == 18, "2K context takes 18 splits");
    check(full_launch_splits(4096, 42) == 34, "4K context takes 34 splits");
    check(full_launch_splits(5000, 42) == 0, "5K context keeps the whole launch");
    check(full_launch_splits(122000, 42) == 0, "122K context keeps the whole launch");
    check(narrowed > 0 && whole > 0, "both narrowed and whole launches occur");

    // Active splits are not monotonic in the key count (5,376 keys: 42 of 128; 5,377: 34 of 160), so a round of several
    // blocks must size its launch by the block with the most active splits, not the furthest one. Every pair of blocks
    // across 4,000-6,000 (the boundary), and a sample of the rest, is covered by the launch.
    check(ik::dspark_active_splits(5376, 42) == 42 && ik::dspark_active_splits(5377, 42) == 34, "the non-monotonic step");
    auto covers = [&](std::vector<std::int32_t> firsts) {
        const int launch = full_launch_splits(std::span<const std::int32_t>(firsts.data(), firsts.size()), 42);
        const int width  = launch == 0 ? 42 : launch;
        for (const std::int32_t f : firsts) {
            if (ik::dspark_active_splits(f + ik::kDSparkBlock, 42) > width) { return false; }
        }
        return true;
    };
    for (int a = 4000; a <= 6000; ++a) {
        for (int b = 4000; b <= 6000; b += 3) {
            check(covers({a, b}), "blocks at " + std::to_string(a) + " and " + std::to_string(b) + " are covered");
        }
    }
    for (int a = 0; a <= 131072; a += 97) {
        for (int b = 0; b <= 131072; b += 1013) { check(covers({a, b}), "blocks at " + std::to_string(a) + " and " + std::to_string(b)); }
    }
    check(covers({5369, 4400}) && covers({4400, 5369, 100, 131000}), "the furthest block is not the widest");
}

} // namespace

int main() {
    launch_buckets();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "draft bucket rules: all checks passed\n";
    return 0;
}
