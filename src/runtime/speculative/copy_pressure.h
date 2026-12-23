#pragma once

// The longest copy a one-row round of a model with offloaded experts may verify (--ngram-draft-tokens). Each further
// column routes further experts, so a long copy pays while the experts a request uses are in the cache and its text is
// repeating, and costs more than it returns while they still arrive: with Mistral 5 Nano, copies of a fixed 31 made three
// edits 5-27 % faster and lost 21-27 % right after a fresh 16K prompt. CopyPolicy then picks a length up to the cap by its
// expected tokens a measured millisecond. The cap never changes a token: a copy is verified against the target's draws.

#include <algorithm>
#include <cstdint>

namespace infernix::runtime::speculative {

class CopyPressure {
public:
    CopyPressure() = default;
    // `usual`: the cap under pressure; `longest`: the cap without. Equal ones make every method a no-op.
    CopyPressure(int usual, int longest) noexcept : usual_(usual), longest_(std::max(usual, longest)) {}

    // A round's routed experts and how many of them were in VRAM.
    void observe_round(std::uint64_t routed, std::uint64_t hits) noexcept {
        if (routed == 0) { return; }
        const double miss = 1.0 - static_cast<double>(std::min(hits, routed)) / static_cast<double>(routed);
        miss_ += kWeight * (miss - miss_);
        // Two thresholds, so a round near one does not switch the cap back and forth.
        if (miss_ > kLeave) { calm_ = false; }
        if (miss_ < kEnter) { calm_ = true; }
    }
    // A copy round that kept `accepted` of its `drafts` drafts.
    void observe_copy(int drafts, int accepted) noexcept { whole_ = drafts > 0 && accepted >= drafts ? whole_ + 1 : 0; }
    // Another request's text says nothing about this one's.
    void start_request() noexcept { whole_ = 0; }

    // The most drafts the next copy may verify.
    [[nodiscard]] int cap() const noexcept { return calm_ && whole_ >= kWhole ? longest_ : usual_; }
    [[nodiscard]] double miss() const noexcept { return miss_; }

private:
    static constexpr double kWeight = 0.2;  // about five rounds
    static constexpr double kEnter  = 0.03; // the share of routed experts missed
    static constexpr double kLeave  = 0.06;
    static constexpr int kWhole     = 2;    // copies in a row kept whole before a longer one

    int usual_ = 0, longest_ = 0, whole_ = 0;
    double miss_ = 1.0; // cold
    bool calm_   = false;
};

} // namespace infernix::runtime::speculative
