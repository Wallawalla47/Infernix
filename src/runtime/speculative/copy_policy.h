#pragma once

// When a one-row round verifies a copy from the request's own history instead of its ordinary round (a drafter's
// proposal, or a plain decode), and how many of its drafts (--ngram-draft-tokens). The choice maximizes expected tokens
// per measured round time. It never decides a token: a copy's draft is kept only where it equals the target's draw.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace infernix::runtime::speculative {

class CopyPolicy {
public:
    static constexpr int kMaxDrafts = 15;

    // What one request's rounds have shown so far.
    struct Request {
        // A copied draft's acceptance given the ones before it, by the length of the match it continues (match_bucket).
        std::array<double, 4> accept{0.75, 0.88, 0.93, 0.96};
        // Tokens of an ordinary round: where a copy was available too, and in all.
        double copyable_tokens = 0, tokens = 0;
        std::uint64_t copyable_rounds = 0, rounds = 0;
    };

    [[nodiscard]] static std::size_t match_bucket(std::uint32_t matched) noexcept {
        return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : 3;
    }

    // Expected tokens of a copy of `drafts` drafts accepted with probability p each, the target's own included.
    [[nodiscard]] static double expected_tokens(double p, int drafts) noexcept {
        double reach = 1, tokens = 1;
        for (int j = 0; j < drafts; ++j) { tokens += reach *= p; }
        return tokens;
    }

    // The drafts to copy of a match of `matched` tokens that continues for `available` more, at a sequence of `context`
    // tokens (0: run the ordinary round). Nothing is copied before an ordinary round of this context has been timed.
    [[nodiscard]] int choose(const Request& request, std::uint32_t matched, int available, std::uint32_t context) {
        const Costs& cost = costs_[context_bucket(context)];
        const int most    = std::min(available, kMaxDrafts);
        if (most < 1 || cost.ordinary_n == 0) { return 0; }
        const double p      = request.accept[match_bucket(matched)];
        const double tokens = request.copyable_rounds != 0 ? request.copyable_tokens
                              : request.rounds != 0        ? request.tokens
                                                           : 1.0 + 0.5 * cost.ordinary_drafts;
        double best = tokens / cost.ordinary_ms * (1 + kMargin);
        int pick    = 0;
        for (int k = 1; k <= most; ++k) {
            const double rate = expected_tokens(p, k) / copy_ms(cost, k);
            if (rate > best) {
                best = rate;
                pick = k;
            }
        }
        if (pick == 0) { return 0; }
        // Now and then the ordinary round runs, and half-way between a copy one draft longer, so both stay measured.
        const std::uint64_t turn = ++picks_ % kProbe;
        if (turn == 0) { return 0; }
        return turn == kProbe / 2 ? std::min(pick + 1, most) : pick;
    }

    // A copy round that verified `drafts` drafts and kept `accepted` of them.
    void observe_copy(Request& request, std::uint32_t matched, int drafts, int accepted, std::uint32_t context,
                      double ms) noexcept {
        double& p = request.accept[match_bucket(matched)];
        for (int j = 0; j < drafts && j <= accepted; ++j) { p += kWeight * ((j < accepted ? 1.0 : 0.0) - p); }
        Costs& cost = costs_[context_bucket(context)];
        average(cost.copy_ms[static_cast<std::size_t>(drafts)], ms, ++cost.copy_n[static_cast<std::size_t>(drafts)]);
    }

    // An ordinary round of `drafts` drafts that gave `tokens` tokens; `copyable`: the history held a copy too.
    void observe_ordinary(Request& request, bool copyable, int drafts, int tokens, std::uint32_t context,
                          double ms) noexcept {
        average(request.tokens, tokens, ++request.rounds);
        if (copyable) { average(request.copyable_tokens, tokens, ++request.copyable_rounds); }
        Costs& cost = costs_[context_bucket(context)];
        average(cost.ordinary_ms, ms, ++cost.ordinary_n);
        average(cost.ordinary_drafts, drafts, cost.ordinary_n);
    }

private:
    static constexpr double kWeight        = 0.125; // of a new observation, once an average has eight
    static constexpr double kMargin        = 0.05;  // a copy's gain over the ordinary round, at least
    static constexpr double kDraftCost     = 0.12;  // an unmeasured verified draft, in ordinary rounds
    static constexpr std::uint64_t kProbe  = 8;

    struct Costs {
        double ordinary_ms = 0, ordinary_drafts = 0;
        std::uint64_t ordinary_n = 0;
        std::array<double, kMaxDrafts + 1> copy_ms{}; // by drafts
        std::array<std::uint64_t, kMaxDrafts + 1> copy_n{};
    };

    // Round times grow with the context: one table a doubling from 2,048 tokens on.
    [[nodiscard]] static std::size_t context_bucket(std::uint32_t context) noexcept {
        return std::min<std::size_t>(std::bit_width(context >> 11U), kContexts - 1);
    }

    static void average(double& mean, double value, std::uint64_t n) noexcept {
        mean += (value - mean) * std::max(kWeight, 1.0 / static_cast<double>(n));
    }

    // Measured at k drafts, between two measured lengths, or a step from the nearest one (the ordinary round is one).
    [[nodiscard]] static double copy_ms(const Costs& cost, int k) noexcept {
        const auto at = [&](int j) { return cost.copy_ms[static_cast<std::size_t>(j)]; };
        const auto n  = [&](int j) { return cost.copy_n[static_cast<std::size_t>(j)]; };
        if (n(k) != 0) { return at(k); }
        int below = 0, above = 0;
        for (int j = 1; j <= kMaxDrafts; ++j) {
            if (n(j) == 0) { continue; }
            if (j < k) { below = j; }
            if (j > k && above == 0) { above = j; }
        }
        if (below != 0 && above != 0) {
            const double t = static_cast<double>(k - below) / (above - below);
            return (1 - t) * at(below) + t * at(above);
        }
        const double step = kDraftCost * cost.ordinary_ms;
        if (below != 0) { return at(below) + step * (k - below); }
        const double ordinary = std::max(0.5 * cost.ordinary_ms,
                                         cost.ordinary_ms + step * (k - cost.ordinary_drafts));
        return above != 0 ? std::min(at(above), ordinary) : ordinary;
    }

    static constexpr std::size_t kContexts = 11;
    std::array<Costs, kContexts> costs_{};
    std::uint64_t picks_ = 0;
};

} // namespace infernix::runtime::speculative
