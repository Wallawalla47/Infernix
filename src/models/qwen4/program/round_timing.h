#pragma once

// The decode round timings that choose Qwen4's draft lengths, as host arithmetic (no CUDA), so their test runs on the
// CPU (tests/models/qwen4/test_round_timing.cpp). ProgramImpl owns the clocks and applies them: observe_round measures
// a round's cycle (its start to the next round's start) and feeds these, rows_propose asks for its plain probes.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::qwen4 {

// A cycle longer than kCycleGapRatio predicted cycles held an idle gap or another call (a prefill chunk, an
// admission) and is no round's; before anything is measured, one past kFirstCycleSeconds is.
inline constexpr double kCycleGapRatio     = 3.0;
inline constexpr double kFirstCycleSeconds = 0.5;

// The cost of one draft in one-row MTP rounds (design 11.3), learned online: the rounds' cycles against their drafter
// steps K, fit as t = a + b K by exponentially weighted least squares (sample decay kDecay, about 50 rounds); a draft
// then costs b / a rounds. The probes (one draft more every kProbeInterval rounds) keep K varied. Until the fit has
// kMinRounds rounds of spread K (kMinSpread of K's mean square), or while it is not positive, the caller's measured
// prior stands.
struct RoundCostFit {
    static constexpr double kDecay     = 0.98;
    static constexpr double kMinRounds = 16.0;
    static constexpr double kMinSpread = 0.02;

    static constexpr std::uint32_t kGapRun = 8; // gaps in a row that are the rounds' own cycles

    double n = 0.0, k = 0.0, kk = 0.0, t = 0.0, kt = 0.0;
    std::uint32_t gaps = 0; // gaps since the last cycle taken

    // The fit's a and b (seconds, seconds per draft); false while it is not determined or positive.
    [[nodiscard]] bool fit(double& a, double& b) const noexcept {
        const double spread = n * kk - k * k;
        if (n < kMinRounds || spread < kMinSpread * n * n) { return false; }
        b = (n * kt - k * t) / spread;
        a = (t - b * k) / n;
        return a > 0.0 && b > 0.0;
    }

    // One cycle of `steps` drafter steps, taken unless it is a gap: past kCycleGapRatio predicted cycles (the fit's,
    // else the mean of those taken), or, with none taken yet, past kFirstCycleSeconds. Without that bound the first
    // cycle predicted itself, so any idle gap there entered the fit: a first cycle of 5 s kept the prior through 160
    // rounds of 6-7 ms, one of 0.506 s through 80 (RX-69).
    //
    // kGapRun gaps in a row are no gaps: the fit is wrong, and starts over from them. Text that drafts well keeps K
    // nearly constant, so a few slow rounds can tilt the line until a plain round costs nearly nothing and a draft the
    // limit. Drafting then stops, every round that follows lies past the bound, and the fit stood for good: a server of
    // Qwen4-35B-A3B verified no drafts but its probes for 20 requests (2027-01-01, 330 tok/s in place of 600; 1 of 13
    // runs). In a simulation of this policy ten rounds at 2.2 to 2.9 times their length do it, one alone does not.
    // Returns whether it was taken.
    bool observe(double steps, double seconds) noexcept {
        double a = 0.0, b = 0.0;
        const double ceiling = fit(a, b) ? kCycleGapRatio * (a + b * steps)
                             : n > 0.0   ? kCycleGapRatio * t / n
                                         : kFirstCycleSeconds;
        if (!(seconds < ceiling)) {
            if (++gaps < kGapRun || !(seconds < kFirstCycleSeconds)) { return false; }
            n = k = kk = t = kt = 0.0;
        }
        gaps = 0;
        n  = kDecay * n + 1.0;
        k  = kDecay * k + steps;
        kk = kDecay * kk + steps * steps;
        t  = kDecay * t + seconds;
        kt = kDecay * kt + steps * seconds;
        return true;
    }
};

// A row count's plain-cycle probes while its plain cycle is unmeasured (rows_propose: resident experts, DFlash2 with
// --draft-tokens auto, a row count without a prior): every `interval`-th proposing opportunity stays plain, and the
// next round of as many rows measures its cycle. A round of another row count between them, or a capture, loses
// that cycle (observe_round); a lost one brings the next probe one opportunity earlier, so a periodic row change
// cannot fall on every probe (RX-71: a six-row round after every eighth five-row round lost all 20 probes of 160
// rounds). After kAttempts probes the row count keeps its prior.
struct PlainCycleProbe {
    static constexpr std::uint32_t kAttempts = 12;

    std::uint64_t opportunities = 0; // proposing opportunities toward the next probe
    std::uint32_t attempts      = 0; // probes taken
    std::uint32_t lost_cycles   = 0; // plain cycles lost to a row change or a capture

    // Whether this opportunity is a probe, with `measured` of the `needed` plain cycles.
    bool take(std::uint32_t measured, std::uint32_t needed, std::uint64_t interval) noexcept {
        if (measured >= needed || attempts >= kAttempts || ++opportunities % interval != 0) { return false; }
        ++attempts;
        return true;
    }
    // A plain round's cycle was lost: the next probe comes one opportunity earlier.
    void lost() noexcept {
        ++opportunities;
        ++lost_cycles;
    }
};

// The kernels a round of `columns` total columns runs change past 8 columns (the narrow column kernels' last) and past 16.
// A cycle measured in one class says little about another: its columns are not between the two, on either side.
[[nodiscard]] constexpr int column_class(std::int32_t columns) noexcept { return columns <= 8 ? 0 : columns <= 16 ? 1 : 2; }

// A row count's cycles by columns a row: [W] seconds and samples, W = 1 a plain round's, and the prior in plain rounds
// (0 where it has none).
struct RowsCosts {
    std::span<const double> seconds;
    std::span<const std::uint32_t> samples;
    std::span<const double> prior;
    std::uint32_t enough = 0; // the samples that make a width measured
};

// The cost of a round of `rows` rows at `width` columns a row, in plain rounds of as many rows.
//
// A drafting row count rarely runs a plain round (its proposal is spent before the width is chosen), so its plain cycle
// may never be measured. The widths are then compared by their own cycles: the most sampled one stands for its prior's
// cost, which gives the plain cycle the others divide by. A width without cycles takes its prior, corrected by the
// nearest narrower measured width of its kernel class.
[[nodiscard]] inline double rows_round_cost(const RowsCosts& c, std::int32_t rows, std::int32_t width) noexcept {
    if (width <= 1) { return 1.0; }
    const auto measured = [&](std::size_t w) { return c.samples[w] >= c.enough && c.seconds[w] > 0.0; };
    const auto prior    = [&](std::size_t w) { return c.prior[w] > 0.0 ? c.prior[w] : 1.0 + 0.45 * static_cast<double>(w - 1); };
    const auto at       = static_cast<std::size_t>(width);
    double plain        = 0.0;
    if (measured(1)) {
        plain = c.seconds[1];
    } else {
        std::size_t anchor = 0;
        for (std::size_t w = 2; w < c.seconds.size(); ++w) {
            if (measured(w) && (anchor == 0 || c.samples[w] > c.samples[anchor])) { anchor = w; }
        }
        if (anchor == 0) { return prior(at); }
        plain = c.seconds[anchor] / prior(anchor);
    }
    if (measured(at)) { return c.seconds[at] / plain; }
    for (std::size_t w = at - 1; w >= 2; --w) {
        if (column_class(rows * static_cast<std::int32_t>(w)) != column_class(rows * width)) { break; }
        if (measured(w)) { return prior(at) * (c.seconds[w] / plain) / prior(w); }
    }
    return prior(at);
}

// Whether a rows round ran proposal work (observe_round times a plain cycle only for one that did not). MTP's drafter
// runs its budgeted steps, none when every row has one output left, so a positive shared length that the budget cut to
// zero steps is a plain round (RX-345); DFlash2 proposes at the shared length before the budget applies.
[[nodiscard]] constexpr bool rows_round_drafted(bool mtp, std::int32_t pair_k, std::int32_t steps) noexcept {
    return mtp ? steps > 0 : pair_k > 0;
}

} // namespace infernix::models::qwen4
