#pragma once

// When a request stops copying from its own history for a few rounds. A long history holds accidental matches: a run that
// occurs twice and goes on differently each time. Their first draft fails, the next round finds the same or a similar
// match, and each costs a verification. One miss is ordinary (an edit begins there, and the text after it is worth
// copying again at once), so only consecutive misses rest the copies, each for twice as long, and one kept copy ends it.
// Where a copy takes the drafter's round (Qwen3.5), one that keeps less than the drafter does is a miss too: in a JSON list of
// records the last record always matches, goes on with another number and keeps three tokens where the drafter keeps fourteen.
// Beside a drafter that good a first copy waits for a match of kCertain tokens (admits()).
// The predicted record of a list (NgramMatch::record) is no copy: that it was kept says nothing of the next copy, which there is the last
// record with its old values, so it is judged by the records before it alone.
// It never decides a token: a copy's draft is kept only where it equals the target's draw.

#include "runtime/speculative/ngram.h"

#include <algorithm>
#include <cstdint>

namespace infernix::runtime::speculative {

class CopyCooldown {
public:
    static constexpr std::uint32_t kPatience = 2;  // consecutive misses before the first rest
    static constexpr std::uint32_t kLongest  = 32; // rounds
    static constexpr std::uint32_t kCertain  = 48; // tokens: a match this long is a copy under way, which nothing holds back
    static constexpr float kStrong           = 9.0F; // drafts a round of a drafter that few copies beat
    static constexpr std::uint32_t kRecord   = 24;   // `matched` of a predicted record that may take a round: sixteen tokens in a row came as predicted

    // Once a round of the request, whatever it verifies: whether it may copy.
    [[nodiscard]] bool begin_round() noexcept {
        if (rest_ == 0) { return true; }
        --rest_;
        return false;
    }

    // A verified copy of `drafts` drafts that kept `accepted`; `enough` of them make it worth its round.
    void observe(std::uint32_t drafts, std::uint32_t accepted, std::uint32_t enough = 1) noexcept {
        if (drafts == 0) { return; }
        proven_ = accepted >= std::clamp(enough, 1U, drafts);
        if (proven_) {
            misses_ = 0;
            return;
        }
        misses_ = std::min(misses_ + 1U, 31U);
        if (misses_ >= kPatience) { rest_ = std::min(kLongest, 1U << (misses_ - kPatience + 1U)); }
    }

    // The same of a round's proposal: a predicted record's is not counted.
    void observe(const NgramMatch& match, std::uint32_t drafts, std::uint32_t accepted, std::uint32_t enough) noexcept {
        if (!match.record) { observe(drafts, accepted, enough); }
    }

    // Whether a round may copy behind a match of `matched` tokens: `rested` is begin_round()'s answer, `kept` the drafts a round of
    // the request's drafter keeps.
    [[nodiscard]] bool admits(bool rested, std::uint32_t matched, float kept) const noexcept {
        return matched >= kCertain || (rested && (proven_ || kept < kStrong));
    }
    [[nodiscard]] bool admits(bool rested, const NgramMatch& match, float kept) const noexcept {
        return match.record ? match.matched >= kRecord : admits(rested, match.matched, kept);
    }

    [[nodiscard]] std::uint32_t resting() const noexcept { return rest_; }

    bool operator==(const CopyCooldown&) const = default;

private:
    std::uint32_t misses_ = 0, rest_ = 0;
    bool proven_ = false; // the last copy was worth its round
};

} // namespace infernix::runtime::speculative
