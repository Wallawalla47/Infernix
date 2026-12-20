#pragma once

// How many drafts one request's round makes and verifies (--draft-tokens auto): the number with the most expected tokens
// per measured millisecond, from each draft's own probability under the drafter (draft_length.h learns what those are
// worth, per request). A drafter that works token by token proposes in stages and asks before each whether to go on.
// The rounds' times less their proposals are fitted online as a fixed part and a part per verified draft. Drafts are
// verified by equality with the target's own draw, so the choice never changes a token.

#include "runtime/speculative/draft_length.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>

namespace infernix::runtime::speculative {

class DraftDepthPolicy {
public:
    struct Request {
        DraftCalibration odds;
        double later = kHopeful; // what a draft past the first stage has lately been worth
        Request() noexcept { odds.reset(); }
    };

    // Drafts to verify, in [0, probabilities.size()], after a proposal of `proposal` ms. Every kProbe-th round verifies
    // one more, so a draft past the present choice is still observed and the round's cost stays measured at several lengths.
    [[nodiscard]] int choose(const Request& request, std::span<const float> probabilities, double proposal = 0.0) noexcept {
        const auto [step, spent] = relative(proposal);
        const int most = static_cast<int>(probabilities.size());
        const int best = calibrated_draft_length(request.odds, probabilities, most, step, spent);
        return ++turns_ % kProbe == 0 ? std::min(best + 1, most) : best;
    }

    // Whether `more` further drafts are worth making after these, whose making took `proposal` ms: the round's best rate
    // with them, at what such drafts have lately been worth, against its best rate without.
    [[nodiscard]] bool extend(const Request& request, std::span<const float> probabilities, int more, double proposal) const noexcept {
        const auto [step, spent] = relative(proposal);
        const double grown = relative(proposal + draft_ms_ * more).second;
        double reach = 1.0, tokens = 1.0, now = 1.0 / (1.0 + spent), then = 1.0 / (1.0 + grown);
        const int made = static_cast<int>(probabilities.size());
        for (int k = 1; k <= made + more; ++k) {
            reach *= k <= made ? request.odds.accept[DraftCalibration::bin(probabilities[static_cast<std::size_t>(k - 1)])]
                               : request.later;
            tokens += reach;
            if (k <= made) { now = std::max(now, tokens / (1.0 + spent + step * k)); }
            then = std::max(then, tokens / (1.0 + grown + step * k));
        }
        return then > now;
    }

    // A further stage made `drafts` drafts in `ms`.
    void extended(int drafts, double ms) noexcept {
        if (ms < kGap * drafts * draft_ms_) { draft_ms_ += 0.05 * (ms / drafts - draft_ms_); }
    }

    // A round verified the first `verified` of these drafts and kept `accepted` of them. It took `ms`, of which the
    // proposal `proposal`. `first`: the drafts every proposal makes (its first stage).
    void observe(Request& request, std::span<const float> probabilities, int verified, int accepted, double ms,
                 double proposal = 0.0, int first = 0) noexcept {
        request.odds.observe(probabilities, static_cast<std::uint32_t>(verified), static_cast<std::uint32_t>(accepted), kWeight);
        if (static_cast<int>(probabilities.size()) <= first) {
            request.later += kRecover * (kHopeful - request.later);
        }
        for (std::size_t j = static_cast<std::size_t>(first); j < probabilities.size(); ++j) {
            request.later += kLater * (request.odds.accept[DraftCalibration::bin(probabilities[j])] - request.later);
        }
        ms -= proposal;
        // A stall is no sample of the cost. The first rounds have nothing to be judged against.
        if (n_ >= kMinRounds && ms * n_ > kGap * t_) { return; }
        n_  = kDecay * n_ + 1.0;
        k_  = kDecay * k_ + verified;
        kk_ = kDecay * kk_ + static_cast<double>(verified) * verified;
        t_  = kDecay * t_ + ms;
        kt_ = kDecay * kt_ + verified * ms;
    }

    // The fitted `fixed + step * verified` in ms, without the proposal. False, with both untouched, until rounds of different lengths tell.
    [[nodiscard]] bool fit(double& fixed, double& step) const noexcept {
        const double spread = n_ * kk_ - k_ * k_;
        if (n_ < kMinRounds || spread < kMinSpread * n_ * n_) { return false; }
        const double b = (n_ * kt_ - k_ * t_) / spread;
        const double a = (t_ - b * k_) / n_;
        if (!(a > 0.0) || !(b > 0.0)) { return false; }
        fixed = a;
        step  = b;
        return true;
    }

private:
    // A verified draft's cost and the proposal's, in fixed parts. Before the fit the proposal counts as part of it.
    [[nodiscard]] std::pair<double, double> relative(double proposal) const noexcept {
        double fixed = 1.0, step = kPriorStep;
        return fit(fixed, step) ? std::pair{step / fixed, proposal / fixed} : std::pair{kPriorStep, 0.0};
    }

    static constexpr double kHopeful      = 0.9;  // `later` before any, and where it returns when none are made
    static constexpr double kRecover      = 0.02;
    static constexpr double kLater        = 0.1;
    static constexpr double kWeight       = 0.125;
    static constexpr double kPriorStep    = 0.15; // a verified draft's cost in rounds without one, before the fit
    static constexpr double kDecay        = 0.98;
    static constexpr double kMinRounds    = 8.0;
    static constexpr double kMinSpread    = 0.02;
    static constexpr double kGap          = 4.0;
    static constexpr std::uint64_t kProbe = 8;

    double n_ = 0.0, k_ = 0.0, kk_ = 0.0, t_ = 0.0, kt_ = 0.0;
    double draft_ms_     = 0.25; // one more draft's making
    std::uint64_t turns_ = 0;
};

} // namespace infernix::runtime::speculative
