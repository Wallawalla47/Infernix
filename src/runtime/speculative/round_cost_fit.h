#pragma once

// The cost of a verified draft, learned online from the rounds themselves, for every drafting policy that weighs a longer
// round against the tokens it may bring. Host arithmetic only.

#include <cstdint>

namespace infernix::runtime::speculative {

// A cycle longer than kCycleGapRatio predicted cycles held an idle gap or another call (a prefill chunk, an
// admission) and is no round's; before anything is measured, one past kFirstCycleSeconds is.
inline constexpr double kCycleGapRatio     = 3.0;
inline constexpr double kFirstCycleSeconds = 0.5;

// The rounds' cycles (one round's start to the next one's) against their drafts K, fit as t = a + b K by exponentially
// weighted least squares (sample decay kDecay, about 50 rounds); a draft then costs b / a rounds. The fit is determined
// once it has MinRounds rounds of spread K (a variance of MinSpread) and both are positive; until then the caller's prior
// stands.
template<int MinRounds, double MinSpread>
struct RoundCostFit {
    static constexpr double kDecay         = 0.98;
    static constexpr std::uint32_t kGapRun = 8; // gaps in a row that are the rounds' own cycles

    double n = 0.0, k = 0.0, kk = 0.0, t = 0.0, kt = 0.0;
    std::uint32_t gaps = 0; // gaps since the last cycle taken

    // The fit's a and b (seconds, seconds per draft); false while it is not determined or positive.
    [[nodiscard]] bool fit(double& a, double& b) const noexcept {
        const double spread = n * kk - k * k;
        if (n < MinRounds || spread < MinSpread * n * n) { return false; }
        b = (n * kt - k * t) / spread;
        a = (t - b * k) / n;
        return a > 0.0 && b > 0.0;
    }

    // One cycle of `drafts` drafts, taken unless it is a gap: past kCycleGapRatio predicted cycles (the fit's,
    // else the mean of those taken), or, with none taken yet, past kFirstCycleSeconds. Without that bound the first
    // cycle predicted itself, so any idle gap there entered the fit: a first cycle of 5 s kept the prior through 160
    // rounds of 6-7 ms, one of 0.506 s through 80 (RX-69).
    //
    // kGapRun gaps in a row are no gaps: the fit is wrong, and starts over from them. Text that drafts well keeps K
    // nearly constant, so a few slow rounds can tilt the line until a plain round costs nearly nothing and a draft the
    // limit. Drafting then stops, every round that follows lies past the bound, and the fit stood for good: a server of
    // Qwen4-35B-A3B verified no drafts but its probes for 20 requests (2027-01-01, 330 tok/s in place of 600; 1 of 13
    // runs). In a simulation of that policy ten rounds at 2.2 to 2.9 times their length do it, one alone does not.
    // Returns whether it was taken.
    bool observe(double drafts, double seconds) noexcept {
        double a = 0.0, b = 0.0;
        const double ceiling = fit(a, b) ? kCycleGapRatio * (a + b * drafts)
                             : n > 0.0   ? kCycleGapRatio * t / n
                                         : kFirstCycleSeconds;
        if (!(seconds < ceiling)) {
            if (++gaps < kGapRun || !(seconds < kFirstCycleSeconds)) { return false; }
            n = k = kk = t = kt = 0.0;
        }
        gaps = 0;
        n  = kDecay * n + 1.0;
        k  = kDecay * k + drafts;
        kk = kDecay * kk + drafts * drafts;
        t  = kDecay * t + seconds;
        kt = kDecay * kt + drafts * seconds;
        return true;
    }
};

} // namespace infernix::runtime::speculative
