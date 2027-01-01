#pragma once

// When a round verifies a copy from a request's own history instead of its ordinary round (a drafter's proposal, or a plain
// decode), and how many of its drafts (--ngram-draft-tokens). The choice maximizes expected tokens per measured round time.
// It never decides a token: a copy's draft is kept only where it equals the target's draw. An instance times the rounds of
// one number of requests.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

#include "runtime/speculative/copy_offer.h"
#include "runtime/speculative/round_times.h"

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
        // A tree round's tokens over those its main chain alone would have given, by kind.
        std::array<double, 2> tree_gain{1.1, 1.1};
    };

    // Trees verify one row a path. Their main chain is a copy, or the drafter's own chain.
    enum class Tree : std::uint8_t { Copy, Drafter };
    static constexpr int kMaxTreeColumns = 48;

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

    // A round of several requests: each one's copy, `available` 0 for one without.
    struct Row {
        const Request* request = nullptr;
        std::uint32_t matched  = 0;
        int available          = 0;
    };
    // The one of `depths` (ascending, each at most kMaxDrafts) to which the round verifies the rows' copies, each as far as it
    // reaches; 0: the ordinary round. A row without a copy gives its one token meanwhile.
    [[nodiscard]] int choose(std::span<const Row> rows, std::span<const int> depths, std::uint32_t context) {
        const Costs& cost = costs_[context_bucket(context)];
        if (depths.empty() || cost.ordinary_n == 0 || std::ranges::none_of(rows, [](const Row& r) { return r.available > 0; })) { return 0; }
        double ordinary = 0;
        for (const Row& r : rows) {
            ordinary += r.available > 0 && r.request->copyable_rounds != 0 ? r.request->copyable_tokens
                        : r.request->rounds != 0                           ? r.request->tokens
                                                                           : 1.0 + 0.5 * cost.ordinary_drafts;
        }
        double best      = ordinary / cost.ordinary_ms * (1 + kMargin);
        std::size_t pick = depths.size();
        for (std::size_t d = 0; d < depths.size(); ++d) {
            double tokens = 0;
            for (const Row& r : rows) { tokens += expected_tokens(r.request->accept[match_bucket(r.matched)], std::min(r.available, depths[d])); }
            const double rate = tokens / copy_ms(cost, depths[d]);
            if (rate > best) {
                best = rate;
                pick = d;
            }
        }
        if (pick == depths.size()) { return 0; }
        const std::uint64_t turn = ++picks_ % kProbe; // as for one row
        if (turn == 0) { return 0; }
        return depths[turn == kProbe / 2 ? std::min(pick + 1, depths.size() - 1) : pick];
    }

    // A copy round that verified `drafts` drafts and kept `accepted` of them.
    void observe_copy(Request& request, std::uint32_t matched, int drafts, int accepted, std::uint32_t context,
                      double ms) noexcept {
        observe_kept(request, matched, drafts, accepted);
        observe_copy_time(drafts, context, ms);
    }
    // Its two halves, for a round of several rows: each row's own drafts, and once the round to the depth `choose` gave.
    static void observe_kept(Request& request, std::uint32_t matched, int drafts, int accepted) noexcept {
        double& p = request.accept[match_bucket(matched)];
        for (int j = 0; j < drafts && j <= accepted; ++j) { p += kWeight * ((j < accepted ? 1.0 : 0.0) - p); }
    }
    void observe_copy_time(int drafts, std::uint32_t context, double ms) noexcept {
        Costs& cost  = costs_[context_bucket(context)];
        const auto k = static_cast<std::size_t>(drafts);
        average(cost.copy_ms[k], round_time(ms, copy_ms(cost, drafts), cost.copy_n[k] == 0), cost.copy_n[k] + 1);
        ++cost.copy_n[k];
    }

    // A copy of `offered` behind a match of `matched` tokens that a round did not run: the tokens it `gave` instead show what the copy
    // would have kept. Without it a request whose first copies failed never copied again.
    void observe_offer(Request& request, std::uint32_t matched, std::span<const std::int32_t> offered, std::span<const std::int32_t> gave) noexcept {
        observe_offered(request.accept[match_bucket(matched)], kWeight, offered, gave);
    }

    // An ordinary round of `drafts` drafts that gave `tokens` tokens; `copyable`: the history held a copy too.
    void observe_ordinary(Request& request, bool copyable, int drafts, int tokens, std::uint32_t context,
                          double ms) noexcept {
        observe_ordinary_row(request, copyable, tokens);
        observe_ordinary_time(drafts, context, ms);
    }

    static void observe_ordinary_row(Request& request, bool copyable, int tokens) noexcept {
        average(request.tokens, tokens, ++request.rounds);
        if (copyable) { average(request.copyable_tokens, tokens, ++request.copyable_rounds); }
    }
    // One sample per physical round, including any padding of shorter rows.
    void observe_ordinary_time(int drafts, std::uint32_t context, double ms) noexcept {
        Costs& cost = costs_[context_bucket(context)];
        average(cost.ordinary_ms, round_time(ms, cost.ordinary_ms, false), ++cost.ordinary_n);
        average(cost.ordinary_drafts, drafts, cost.ordinary_n);
    }

    // Expected tokens per ms of a tree whose main chain gives `main_tokens`, verified as `columns` columns in rows of
    // `width`. 0 before an ordinary round of this context has been timed.
    [[nodiscard]] double tree_rate(const Request& request, Tree kind, double main_tokens, int width, int columns,
                                   std::uint32_t context) const noexcept {
        const Costs& cost = costs_[context_bucket(context)];
        if (cost.ordinary_n == 0 || columns < 1 || columns > kMaxTreeColumns) { return 0; }
        return request.tree_gain[index(kind)] * main_tokens / tree_ms(cost, kind, width, columns);
    }
    // The same of the chain the tree would replace: a copy of `drafts` drafts, or the ordinary round.
    [[nodiscard]] double copy_rate(const Request& request, std::uint32_t matched, int drafts, std::uint32_t context) const noexcept {
        const Costs& cost = costs_[context_bucket(context)];
        return cost.ordinary_n == 0 ? 0 : expected_tokens(request.accept[match_bucket(matched)], drafts) / copy_ms(cost, drafts);
    }
    [[nodiscard]] double ordinary_rate(const Request& request, std::uint32_t context) const noexcept {
        const Costs& cost = costs_[context_bucket(context)];
        return cost.ordinary_n == 0 || request.rounds == 0 ? 0 : request.tokens / cost.ordinary_ms;
    }
    // Whether an offered tree runs: the faster of the two, and now and then the other, so both stay measured. Each
    // probe without a change of mind doubles the offers to the next.
    [[nodiscard]] bool take_tree(Tree kind, double tree, double chain) noexcept {
        if (tree <= 0 || chain <= 0) { return false; }
        Probes& p       = probes_[index(kind)];
        const bool best = tree > chain * (1 + kMargin);
        ++p.offers;
        if (best != p.chose) {
            p.chose = best;
            p.gap   = kTreeProbe;
            p.next  = p.offers + kTreeProbe;
        } else if (p.offers >= p.next) {
            p.gap  = std::min(2 * p.gap, kTreeProbeLimit);
            p.next = p.offers + p.gap;
            return !best;
        }
        return best;
    }
    // A tree round: `tokens` it gave, and how many of the main chain's `main_drafts` drafts stood (as the round cut
    // them). `matched`: the copy's match, for a copy's tree.
    void observe_tree(Request& request, Tree kind, std::uint32_t matched, int main_drafts, int main_accepted, int tokens,
                      int columns, std::uint32_t context, double ms) noexcept {
        double& gain = request.tree_gain[index(kind)];
        gain += kWeight * (static_cast<double>(tokens) / (1 + main_accepted) - gain);
        if (kind == Tree::Copy) {
            double& p = request.accept[match_bucket(matched)];
            for (int j = 0; j < main_drafts && j <= main_accepted; ++j) { p += kWeight * ((j < main_accepted ? 1.0 : 0.0) - p); }
        }
        Costs& cost  = costs_[context_bucket(context)];
        const auto c = static_cast<std::size_t>(std::clamp(columns, 0, kMaxTreeColumns));
        const bool first      = cost.tree_n[index(kind)][c] == 0;
        const double expected = first ? cost.ordinary_ms * (1 + kDraftCost * columns) : cost.tree_ms[index(kind)][c];
        average(cost.tree_ms[index(kind)][c], round_time(ms, expected, first), ++cost.tree_n[index(kind)][c]);
    }

private:
    static constexpr std::uint64_t kTreeProbe = 32, kTreeProbeLimit = 1024;
    struct Probes {
        std::uint64_t offers = 0, next = kTreeProbe, gap = kTreeProbe;
        bool chose = false;
    };
    [[nodiscard]] static constexpr std::size_t index(Tree kind) noexcept { return static_cast<std::size_t>(kind); }
    static constexpr double kWeight        = 0.125; // of a new observation, once an average has eight
    static constexpr double kMargin        = 0.05;  // a copy's gain over the ordinary round, at least
    static constexpr double kDraftCost     = 0.12;  // an unmeasured verified draft, in ordinary rounds
    static constexpr std::uint64_t kProbe  = 8;

    struct Costs {
        double ordinary_ms = 0, ordinary_drafts = 0;
        std::uint64_t ordinary_n = 0;
        std::array<double, kMaxDrafts + 1> copy_ms{}; // by drafts
        std::array<std::uint64_t, kMaxDrafts + 1> copy_n{};
        std::array<std::array<double, kMaxTreeColumns + 1>, 2> tree_ms{}; // by columns
        std::array<std::array<std::uint64_t, kMaxTreeColumns + 1>, 2> tree_n{};
    };

    // Measured at these columns, else a step from the nearest measured tree, else from the chain of its width.
    [[nodiscard]] static double tree_ms(const Costs& cost, Tree kind, int width, int columns) noexcept {
        const auto& ms = cost.tree_ms[index(kind)];
        const auto& n  = cost.tree_n[index(kind)];
        if (n[static_cast<std::size_t>(columns)] != 0) { return ms[static_cast<std::size_t>(columns)]; }
        const double step = kDraftCost * cost.ordinary_ms;
        int closest          = 0;
        for (int c = 1; c <= kMaxTreeColumns; ++c) {
            if (n[static_cast<std::size_t>(c)] != 0 && (closest == 0 || std::abs(c - columns) < std::abs(closest - columns))) { closest = c; }
        }
        if (closest != 0) { return std::max(0.5 * cost.ordinary_ms, ms[static_cast<std::size_t>(closest)] + step * (columns - closest)); }
        const double chain = kind == Tree::Copy ? copy_ms(cost, std::clamp(width - 1, 1, kMaxDrafts)) : cost.ordinary_ms;
        return chain + step * (columns - width);
    }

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
    std::array<Probes, 2> probes_{};
    std::uint64_t picks_ = 0;
};

} // namespace infernix::runtime::speculative
