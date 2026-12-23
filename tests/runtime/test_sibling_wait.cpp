// Whether a request waits for the snapshot of a lane that computes the same beginning (runtime/prefix_cache/sibling_wait.h):
// the divergence it finds, the tap it asks for, and the cases it computes the shared part itself.

#include "runtime/prefix_cache/sibling_wait.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace pc = infernix::runtime::prefix_cache;
using infernix::TokenId;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct Prompt {
    std::vector<TokenId> tokens;
    std::vector<std::uint64_t> hashes, extras;
    // `shared` common tokens, then the prompt's own.
    Prompt(std::uint32_t shared, std::uint32_t own, TokenId mark) {
        for (std::uint32_t i = 0; i < shared; ++i) { tokens.push_back(static_cast<TokenId>(i % 1000)); }
        for (std::uint32_t i = 0; i < own; ++i) { tokens.push_back(mark); }
        hashes = pc::block_lookup_hashes(tokens, extras);
    }
    [[nodiscard]] pc::PromptKeys keys() const { return {tokens, hashes, extras}; }
};

// A resident model's calls cost their tokens; an offloaded one's, mostly the call.
pc::CacheCostModel resident() {
    pc::CacheCostModel cost;
    cost.chunk_seconds = 5.0e-3;
    cost.token_seconds = 1.0 / 16'700;
    return cost;
}
pc::CacheCostModel offloaded() {
    pc::CacheCostModel cost;
    cost.chunk_tokens        = 4096;
    cost.chunk_seconds       = 0.75;
    cost.call_route_fraction = 10.0 / 512;
    cost.token_seconds       = 4.6e-5;
    return cost;
}

const auto any = [](const pc::SiblingPrompt&, std::uint32_t) { return true; };

std::optional<pc::SiblingWait> ask(const Prompt& prompt, const pc::SiblingPrompt& lane, std::uint32_t reuse = 0,
                                   const pc::CacheCostModel& cost = resident(), double limit = 15.0, bool successors = false) {
    return pc::sibling_wait(prompt.keys(), reuse, std::span(&lane, 1), cost, {.limit_seconds = limit}, successors, any);
}

void test_divergence() {
    const Prompt mine(12'000, 500, 5001), other(12'000, 900, 5002);
    const pc::SiblingPrompt lane{.keys = other.keys(), .lane = 3};
    auto wait = ask(mine, lane);
    require(wait && wait->lane == 3 && wait->target == 11'968, "the block boundary below the divergence");
    wait = ask(mine, lane, 0, resident(), 15.0, true);
    require(wait && wait->target == 11'967, "a token before it where no snapshot may end a block");
    // A prompt that is all shared keeps a token of its own.
    const Prompt inside(6'400, 0, 0);
    wait = ask(inside, lane);
    require(wait && wait->target == 6'336, "the last block stays its own");
    // Equal tokens under another key (an image) are not shared.
    Prompt image = mine, plain = other;
    image.extras.assign(image.hashes.size(), 0);
    image.extras[40] = 77;
    wait = ask(image, {.keys = plain.keys()});
    require(wait && wait->target == 40 * 64, "a block of another key ends the shared part");
}

void test_refusals() {
    const Prompt mine(12'000, 500, 5001), other(12'000, 900, 5002), stranger(0, 9'000, 5003), brief(200, 500, 5004);
    pc::SiblingPrompt lane{.keys = other.keys()};
    require(!ask(stranger, lane), "nothing shared");
    require(!ask(brief, lane), "too little shared");
    require(!ask(mine, lane, 11'900), "the cache serves nearly all of it");
    require(ask(mine, lane, 11'000).has_value(), "but not where it serves less");
    require(!ask(mine, lane, 0, resident(), 1.0), "a wait past the limit");
    require(!ask(mine, lane, 0, resident(), 0.0), "coalescing off");
    lane.computed = 11'968;
    require(!ask(mine, lane), "the lane is past the divergence");
    lane.computed = 4'096;
    require(ask(mine, lane).has_value(), "but not while it is before it");
    lane.captured = 11'968;
    require(!ask(mine, lane), "the lane holds that snapshot already");
    lane.captured = 0;
    lane.lane = 5;
    require(!pc::sibling_wait(mine.keys(), 0, std::span(&lane, 1), resident(), {.limit_seconds = 15.0}, false,
                              [](const pc::SiblingPrompt& l, std::uint32_t at) { return l.lane != 5 || at != 11'968; }),
            "a position one of them cannot resume at, or whose snapshot the store refuses");
}

void test_costs() {
    // An offloaded model's cut costs a call, so a short shared part is not worth one and a long one is.
    const Prompt mine(8'000, 3'000, 5001), other(8'000, 3'000, 5002), small(300, 3'000, 5001), smaller(300, 3'000, 5002);
    require(ask(mine, {.keys = other.keys()}, 0, offloaded()).has_value(), "two calls saved for one more");
    require(!ask(small, {.keys = smaller.keys()}, 0, offloaded()), "a call more to save part of one");
    // Where calls cost their tokens, the cut and the snapshot's transfers decide.
    const pc::SiblingPrompt lane{.keys = smaller.keys()};
    const auto priced = [&](double split, double snapshot) {
        return pc::sibling_wait(small.keys(), 0, std::span(&lane, 1), resident(),
                                {.limit_seconds = 15.0, .split_seconds = split, .snapshot_seconds = snapshot}, false, any).has_value();
    };
    require(priced(0.0, 0.0) && priced(0.006, 0.0) && priced(0.0, 0.006), "256 tokens, 15 ms, for a call of 5 ms");
    require(!priced(0.012, 0.0), "not for a dearer cut");
    require(!priced(0.0, 0.012), "nor for a dearer snapshot");
    std::vector<pc::PlannedTap> ends{{.position = 256}};
    const pc::SiblingPrompt cut{.keys = smaller.keys(), .taps = ends};
    require(pc::sibling_wait(small.keys(), 0, std::span(&cut, 1), resident(), {.limit_seconds = 15.0, .split_seconds = 0.012}, false, any).has_value(),
            "a cut the lane makes anyway costs nothing more");
    // A tap the lane plans just before the divergence serves in place of another cut, a far one does not.
    std::vector<pc::PlannedTap> taps{{.position = 2'000}, {.position = 7'900}};
    auto wait = ask(mine, {.keys = other.keys(), .taps = taps}, 0, offloaded());
    require(wait && wait->target == 7'900, "the planned tap serves");
    taps.pop_back();
    wait = ask(mine, {.keys = other.keys(), .taps = taps}, 0, offloaded());
    require(wait && wait->target == 8'000, "a far tap does not");
    taps = {{.position = 7'900, .placement = pc::TapPlacement::Flexible}};
    wait = ask(mine, {.keys = other.keys(), .taps = taps}, 0, offloaded());
    require(wait && wait->target == 8'000, "nor one that may move");
    wait = ask(mine, {.keys = other.keys(), .taps = taps, .placed = true}, 0, offloaded());
    require(wait && wait->target == 7'900, "unless the lane has placed it");
    taps = {{.position = 7'800}, {.position = 7'900}};
    wait = ask(mine, {.keys = other.keys(), .taps = taps}, 0, offloaded());
    require(wait && wait->target == 7'900, "the deepest planned tap that serves");
    // The deepest of several lanes.
    const Prompt far(8'000, 3'000, 5002), near_(2'000, 3'000, 5003);
    const std::vector<pc::SiblingPrompt> lanes{{.keys = near_.keys(), .lane = 0}, {.keys = far.keys(), .lane = 1}, {.keys = near_.keys(), .lane = 2}};
    wait = pc::sibling_wait(mine.keys(), 0, lanes, resident(), {.limit_seconds = 15.0}, false, any);
    require(wait && wait->lane == 1, "the lane that shares most");
}

void test_tap() {
    std::vector<pc::PlannedTap> taps{{.position = 100}, {.position = 900, .placement = pc::TapPlacement::Flexible}};
    pc::tap_for_sibling(taps, 500);
    require(taps.size() == 3 && taps[1] == pc::PlannedTap{.position = 500, .placement = pc::TapPlacement::Exact, .boundary = true},
            "a new tap in order");
    pc::tap_for_sibling(taps, 900);
    require(taps.size() == 3 && taps[2].placement == pc::TapPlacement::Exact && taps[2].boundary, "a planned one becomes exact");
    pc::tap_for_sibling(taps, 2'000);
    require(taps.size() == 4 && taps[3].position == 2'000, "one behind the last");
}

} // namespace

int main() {
    try {
        test_divergence();
        test_refusals();
        test_costs();
        test_tap();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("PASS sibling wait");
    return 0;
}
