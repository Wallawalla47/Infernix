// How fast decode brings missed experts into VRAM (runtime/expert_offload/decode_promotions.h): one a token while the cache fills and while the
// text has turned to another kind, one an interval otherwise.

#include "runtime/expert_offload/decode_promotions.h"

#include <cstdio>

namespace {

using infernix::runtime::expert_offload::DecodePromotions;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what);
    failures += ok ? 0 : 1;
}

// `rounds` rounds of one token whose columns found `percent` of their experts: how many a layer brought in, at one every four tokens.
std::size_t play(DecodePromotions& promotions, int rounds, int percent, bool filling = false) {
    std::size_t brought = 0;
    for (int i = 0; i < rounds; ++i) {
        promotions.observe(static_cast<std::uint64_t>(percent), 100);
        brought += promotions.budget(1, filling, 4);
    }
    return brought;
}

} // namespace

int main() {
    {
        DecodePromotions fresh;
        check(fresh.budget(8, false, 4) == 2 && fresh.budget(1, false, 4) == 0 && fresh.budget(3, false, 4) == 1, "one every four tokens, the rest carried over");
        check(fresh.budget(5, true, 4) == 5, "one a token while the cache fills");
        check(fresh.budget(4, false, 0) == 4, "an interval of nothing");
    }
    {
        DecodePromotions steady;
        check(play(steady, 400, 90) == 100 && !steady.behind(), "a steady text");
        const std::size_t turned = play(steady, 24, 60);
        check(steady.behind() && turned > 20, "a text of another kind is followed at one a token within a few rounds");
        check(steady.budget(2, false, 4) == 2 && steady.budget(10, false, 4) == 3, "at most three a layer behind one round");
        check(steady.budget(40, false, 4) == 10, "or what the interval gives, if that is more");
        (void)play(steady, 40, 90);
        check(!steady.behind() && play(steady, 40, 90) == 10, "and at the old rate once it is caught up");
    }
    {
        DecodePromotions small; // a cache that always finds little is not behind
        check(play(small, 400, 45) == 100 && !small.behind(), "a small cache");
        // A text whose experts the cache can never hold: the usual share gives in, and with it the faster rate.
        (void)play(small, 1000, 30);
        check(!small.behind(), "a text that stays harder");
    }
    {
        DecodePromotions noisy;
        int behind = 0;
        for (int i = 0; i < 400; ++i) {
            noisy.observe(static_cast<std::uint64_t>(i % 2 == 0 ? 94 : 86), 100);
            behind += noisy.behind() ? 1 : 0;
        }
        noisy.observe(0, 0); // a round without routes says nothing
        check(behind == 0 && !noisy.behind(), "rounds that differ by eight points in turn");
    }
    return failures == 0 ? 0 : 1;
}
