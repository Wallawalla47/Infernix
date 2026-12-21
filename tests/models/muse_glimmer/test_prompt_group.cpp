// How several lanes' prompt tails share a call (program/prompt_group.h): every token once, in its lane's order, in rows a call can take,
// and never more columns than one row a lane.

#include "models/muse_glimmer/program/prompt_group.h"

#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix::models::muse_glimmer;

void require(bool good, const std::string& why) {
    if (!good) { throw std::runtime_error(why); }
}

void check(const PromptGroup& g, const std::vector<PromptTail>& tails, std::uint32_t most, std::uint32_t context) {
    require(g.columns() <= most && g.rows <= CallWords::kLaneWords && g.width <= kRingSpareRows, "a call wider than allowed");
    std::uint32_t rows = 0;
    for (std::size_t r = 0; r < tails.size(); ++r) {
        const auto& lane = g.lanes[r];
        const auto& tail = tails[r];
        require(lane.column == rows * g.width && lane.rows != 0, "the lanes' rows do not follow one another");
        rows += lane.rows;
        require(lane.base <= tail.first && tail.first - lane.base < PromptGroup::kPositions && (!g.aligned || lane.base % PromptGroup::kPositions == 0),
                "a lane's first column");
        require(g.aligned || lane.base == tail.first, "one row a lane starts at its first token");
        const std::uint32_t end = lane.base + lane.rows * g.width;
        require(tail.first + tail.count <= end && tail.first + tail.count + g.width > end && end <= context, "a lane's rows do not end with its tokens");
        require(lane.at(tail.first) == lane.column + tail.first - lane.base && lane.at(tail.first + tail.count - 1) < (rows * g.width), "a token's column");
    }
    require(rows == g.rows, "the call's rows");
}

// The columns of one row a lane, as wide as the longest: 0 where the ring, the call or the context does not take them.
std::uint32_t rectangle_of(std::span<const PromptTail> tails, std::uint32_t most, std::uint32_t context) {
    std::uint32_t widest = 0, last = 0;
    for (const PromptTail& t : tails) { widest = std::max(widest, t.count), last = std::max(last, t.first); }
    const std::uint32_t columns = widest * static_cast<std::uint32_t>(tails.size());
    return widest <= kRingSpareRows && columns <= most && last + widest <= context ? columns : 0;
}

} // namespace

int main() {
    try {
        // The design's skew: seven tails of 8 beside one of 64 took 512 columns.
        std::vector<PromptTail> skew(7, {4096, 8});
        skew.push_back({4096, 64});
        const auto after = PromptGroup::of(skew, 2048, 32768);
        check(after, skew, 2048, 32768);
        require(rectangle_of(skew, 2048, 32768) == 512 && after.columns() == 120 && after.aligned, "the skewed group: " + std::to_string(after.columns()) + " columns");

        // Eight fresh prompts of 200 tokens: no call of one row a lane takes them.
        const std::vector<PromptTail> fresh(8, {0, 200});
        const auto whole = PromptGroup::of(fresh, 2048, 32768);
        check(whole, fresh, 2048, 32768);
        require(whole.columns() <= 1792 && rectangle_of(fresh, 2048, 32768) == 0 && PromptGroup::of(fresh, 1024, 32768).rows == 0,
                "eight fresh prompts");

        // Past the ring's first turn a lane brings no more than the spare rows, which overwrite nothing its first rows read.
        require(PromptGroup::takes(kTargetRingSlots - 200, 200) && !PromptGroup::takes(kTargetRingSlots - 199, 200) &&
                    PromptGroup::takes(100000, kRingSpareRows) && !PromptGroup::takes(100000, kRingSpareRows + 1) && !PromptGroup::takes(0, 0) &&
                    !PromptGroup::takes(0, PromptGroup::kFreshColumns + 1),
                "the tokens a lane may bring");

        std::mt19937 draw(20261221);
        std::uint64_t packed = 0, rectangle = 0, live = 0;
        int refused = 0;
        for (int n = 0; n < 200000; ++n) {
            std::vector<PromptTail> tails(1 + draw() % kMaxLanes);
            const std::uint32_t context = 2048 + draw() % 4096, most = n % 2 == 0 ? 2048 : 1024;
            for (auto& t : tails) {
                t.count = 1 + draw() % (n % 3 == 0 ? 256 : 64);
                t.first = draw() % (context - t.count + 1);
                if (!PromptGroup::takes(t.first, t.count)) { t.first %= kTargetRingSlots - t.count + 1; }
            }
            const std::uint32_t widest = rectangle_of(tails, most, context);
            const auto g               = PromptGroup::of(tails, most, context);
            if (g.rows == 0) {
                require(widest == 0, "packing refused a group that one row a lane takes");
                ++refused;
                continue;
            }
            check(g, tails, most, context);
            if (widest == 0) { continue; }
            require(g.columns() <= widest, "packing widened a call");
            packed += g.columns(), rectangle += widest;
            for (const auto& t : tails) { live += t.count; }
        }
        require(packed * 10 < rectangle * 8, "packing saves less than a fifth of the columns");
        std::cout << "OK Muse prompt groups: " << live << " tokens in " << packed << " columns, one row a lane " << rectangle << "; " << refused << " groups refused\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
}
