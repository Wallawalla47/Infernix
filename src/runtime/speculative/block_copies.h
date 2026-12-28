#pragma once

// When a request that reprints a text verifies a long copy as one prompt call instead of in copy rounds (Qwen4-35B-A3B's
// block-copies fast path). A copy round is at most 16 columns wide, each computed as decoding does; a prompt call takes 128
// columns in little more time, but where the copy ends inside it the call is run again up to there. So a block follows only
// copies that were kept whole, and blocks go on only while they give more tokens a millisecond than those copies did.

#include "runtime/speculative/round_times.h"

#include <algorithm>
#include <cstdint>

namespace infernix::runtime::speculative {

class BlockCopies {
public:
    static constexpr int kShortest = 47, kLongest = 127; // drafts: calls of 48 to 128 columns
    static constexpr std::uint32_t kMatch = 32;          // the tokens that must already agree

    // A copy round kept `accepted` of `drafts`; the longest one has `longest`.
    void observe_copy(int drafts, int accepted, int longest) noexcept {
        whole_ = drafts >= longest && accepted >= drafts ? whole_ + 1 : 0;
    }
    // A whole copy round of `tokens` tokens took `ms`, its commit included.
    void observe_copy_time(int tokens, double ms) noexcept { average(copy_ms_, ms / tokens); }

    // The last rounds were whole copies and no failed block is waited out.
    [[nodiscard]] bool ready() noexcept {
        if (whole_ < kWhole) { return false; }
        if (rest_ == 0) { return true; }
        --rest_;
        return false;
    }
    // The drafts of a block, of `available` that the history offers (0: too few).
    [[nodiscard]] int length(int available) const noexcept {
        const int drafts = std::min(available, longest_);
        return drafts >= kShortest ? drafts : 0;
    }
    // A block kept `accepted` of `drafts`. One that ended early is followed by copy rounds first, and by a shorter block.
    void observe_block(int drafts, int accepted) noexcept {
        tokens_  = accepted + 1;
        longest_ = accepted >= drafts ? kLongest : kLongest / 2;
        if (accepted < drafts) { whole_ = 0; }
    }
    // The last block took `ms`, its commit included.
    void observe_block_time(double ms) noexcept {
        if (tokens_ == 0) { return; }
        average(block_ms_, ms / tokens_);
        tokens_ = 0;
        if (copy_ms_ > 0 && block_ms_ > copy_ms_) {
            rest_     = gap_;
            gap_      = std::min(2 * gap_, kLongestGap);
            block_ms_ = 0; // the next one is judged by itself
        } else {
            gap_ = kGap;
        }
    }

private:
    static constexpr int kWhole = 2;
    static constexpr int kGap = 16, kLongestGap = 512; // rounds

    // A token's time as the averages keep it (round_times.h).
    static void average(double& mean, double value) noexcept {
        mean = mean > 0 ? mean + 0.25 * (round_time(value, mean, false) - mean) : value;
    }

    int whole_ = 0, rest_ = 0, gap_ = kGap, longest_ = kLongest / 2, tokens_ = 0;
    double copy_ms_ = 0, block_ms_ = 0; // a token
};

} // namespace infernix::runtime::speculative
