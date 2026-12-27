#pragma once

// How many missed experts a layer may bring into VRAM behind a decode or verification round.
//
// While the session fills the cache: one a token. Then one every few tokens (`interval`, by the link), as most misses of a steady text are
// one-offs that cost more on the link than they save. But where the text turns to another kind, the cache holds the wrong experts and at that
// rate needs hundreds of tokens to follow: Flash-Next's first JSON reply behind prose found 67 % of its experts in VRAM, the next one 90 %.
// So once the last rounds find clearly fewer than the session usually does, it is one a token again until they find as many (IC-208), but
// few a round: a drafted JSON round advances ten tokens, and ten experts a layer are more than the link carries before the next one. They
// queued up, and the next prompt waited half a second behind them.
// Against the session's own usual share, not a fixed one: a small cache always finds fewer, and there more loads would only push each
// other out. That share follows too, so a text whose experts never fit ends the faster rate as well.
// Only a family that reports its rounds (observe) gets the faster rate: Flash-Next. Where decode waits for the link already, the copies hold
// its misses up (the 122B's JSON replies: -23 %).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace infernix::runtime::expert_offload {

class DecodePromotions {
public:
    static constexpr std::size_t kPerLayer = 1;
    static constexpr double kRecent = 1.0 / 8, kUsual = 1.0 / 256; // a round's weight in each share
    static constexpr double kBehind = 0.05, kCaughtUp = 0.01;      // how far under the usual share the recent one is where it starts and ends
    static constexpr std::uint32_t kBehindPerRound = 3;            // the most a layer brings in behind one round then, if the interval gives no more

    // After a round: how many experts its columns routed to, and how many of them lay in VRAM.
    void observe(std::uint64_t hits, std::uint64_t routed) noexcept {
        if (routed == 0) { return; }
        const double share = static_cast<double>(hits) / static_cast<double>(routed);
        recent_            = seen_ ? recent_ + kRecent * (share - recent_) : share;
        usual_             = seen_ ? usual_ + kUsual * (share - usual_) : share;
        seen_              = true;
        behind_            = recent_ < usual_ - (behind_ ? kCaughtUp : kBehind);
    }
    [[nodiscard]] bool behind() const noexcept { return behind_; }

    // Behind a round that advanced `tokens`. Promotions follow tokens, not rounds, so a drafted round warms the cache per token as plain decode does.
    [[nodiscard]] std::size_t budget(std::uint32_t tokens, bool filling, std::uint64_t interval) noexcept {
        if (filling) { return kPerLayer * tokens; }
        carried_ += tokens;
        std::uint64_t due = carried_ / std::max<std::uint64_t>(interval, 1);
        carried_ %= std::max<std::uint64_t>(interval, 1);
        if (behind_) { due = std::max<std::uint64_t>(due, std::min(tokens, kBehindPerRound)); }
        return static_cast<std::size_t>(due) * kPerLayer;
    }

private:
    double recent_ = 0, usual_ = 0;
    bool seen_ = false, behind_ = false;
    std::uint64_t carried_ = 0; // tokens since the last one the interval gave
};

} // namespace infernix::runtime::expert_offload
