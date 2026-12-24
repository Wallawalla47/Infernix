// The block drafters' calibrated draft length (runtime/speculative/draft_length.h): the calibrated
// length against a direct evaluation of expected tokens per round time, the expected tokens of a
// prefix, the calibration's updates, and a two-row round's width (pair_draft_width) against the
// best of every pair of row lengths under the padded round's cost.

#include "runtime/speculative/draft_length.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using infernix::runtime::speculative::calibrated_draft_length;
using infernix::runtime::speculative::DraftCalibration;
using infernix::runtime::speculative::expected_draft_tokens;
using infernix::runtime::speculative::pair_draft_width;
using infernix::runtime::speculative::sequential_draft_length;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

// The k in [0, most] with the highest expected tokens per round time, by exhaustive evaluation: a round of k >= 1
// drafts costs 1 + f + v + w * k plain rounds, one of none 1 + f.
int brute_force(const DraftCalibration& c, const std::vector<float>& p, int most, double w, double f, double v = 0.0) {
    int best = 0;
    double best_score = 1.0 / (1.0 + f);
    for (int k = 1; k <= most; ++k) {
        double tokens = 1.0;
        for (int j = 1; j <= k; ++j) {
            double reach = 1.0;
            for (int i = 0; i < j; ++i) { reach *= c.rate(p[static_cast<std::size_t>(i)], static_cast<std::size_t>(i)); }
            tokens += reach;
        }
        const double score = tokens / (1.0 + f + v + w * k);
        if (score > best_score + 1e-12) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

// The expected tokens per round time of verifying k drafts (k = 0: a plain round, 1 + f).
double score_of(const DraftCalibration& c, const std::vector<float>& p, int k, double w, double f, double v) {
    return k == 0 ? 1.0 / (1.0 + f) : expected_draft_tokens(c, p, k) / (1.0 + f + v + w * k);
}

// A two-row round's best expected tokens per round time over every pair of row lengths (ka, kb),
// ka, kb in [least_x, n_x], the round costing 1 + f + w * max(ka, kb) (the shorter row padded).
double best_pair_score(const std::vector<double>& ta, int least_a, int na, const std::vector<double>& tb, int least_b,
                       int nb, double w, double f) {
    double best = -1.0;
    for (int ka = least_a; ka <= na; ++ka) {
        for (int kb = least_b; kb <= nb; ++kb) {
            const double score = (ta[static_cast<std::size_t>(ka)] + tb[static_cast<std::size_t>(kb)]) /
                                 (1.0 + f + w * std::max(ka, kb));
            best = std::max(best, score);
        }
    }
    return best;
}

// Row tokens for pair_draft_width over k in [0, most]: a row with n drafts verifies min(k, n).
std::vector<double> row_tokens(const DraftCalibration& c, const std::vector<float>& p, int n, int most) {
    std::vector<double> out;
    const std::vector<float> drafts(p.begin(), p.begin() + n);
    for (int k = 0; k <= most; ++k) { out.push_back(expected_draft_tokens(c, drafts, k)); }
    return out;
}

// A copy row of n drafts at acceptance a: 1 + a + ... + a^min(k, n).
std::vector<double> copy_tokens(double a, int n, int most) {
    std::vector<double> out;
    double tokens = 1.0, reach = 1.0;
    for (int k = 0; k <= most; ++k) {
        if (k > 0 && k <= n) {
            reach *= a;
            tokens += reach;
        }
        out.push_back(tokens);
    }
    return out;
}

} // namespace

namespace {

// RX-01: the output law of sampled drafting with the rejection rule, enumerated exactly, when the width policy reads
// the drafts' confidences. Three tokens, two positions of target law p1 and p2(.|x1) and proposal law q1 and
// q2(.|d1) (p != q, the second step depending on the first), three output tokens left: round 1 drafts at most two,
// and when it commits one token, round 2 (one token left to judge) drafts at most one. A verified draft d is accepted
// with min(1, p(d) / q(d)), else replaced from max(p - q, 0); a fully accepted chain adds the target's own token.
// The joint law of the first two output tokens must be p1(x1) p2(x2 | x1) whatever the width, provided the width is
// chosen from confidences that do not depend on the drafts it decides about.
enum class Confidence {
    Pilot,      // the selector's pilot: each step's sum q(x)^2 along the chain of best tokens (no draw read)
    Drawn,      // the drawn token's probability (the defect)
    StepMaxima, // each step's maximum along the drawn chain (depends on earlier draws)
    Chained,    // each step's sum q(x)^2 along the drawn chain, the length chosen draft by draft (DSpine2)
    ChainedAll, // the same values, the length chosen from all of them at once
};

using Law = std::array<double, 3>;

struct Laws {
    Law p1, q1;
    std::array<Law, 3> p2, q2; // given the first token
};

std::size_t best_of(const Law& law) {
    return static_cast<std::size_t>(std::max_element(law.begin(), law.end()) - law.begin());
}

// The residual law max(p - q, 0), normalized (p itself when q covers it everywhere: then nothing is rejected).
Law residual(const Law& p, const Law& q) {
    Law r{};
    double total = 0.0;
    for (std::size_t x = 0; x < 3; ++x) { total += (r[x] = std::max(p[x] - q[x], 0.0)); }
    if (total <= 0.0) { return p; }
    for (double& v : r) { v /= total; }
    return r;
}

// One position's verification of draft d (law q, target p): P(output x) when d is verified.
Law verify_one(const Law& p, const Law& q, std::size_t d) {
    Law out{};
    const double accept = std::min(1.0, p[d] / q[d]);
    out[d] += accept;
    const Law r = residual(p, q);
    for (std::size_t x = 0; x < 3; ++x) { out[x] += (1.0 - accept) * r[x]; }
    return out;
}

std::array<std::array<double, 3>, 3> sampled_law(const Laws& L, Confidence mode, double per_draft, double proposal,
                                                 double verify) {
    DraftCalibration c;
    c.reset();
    std::array<std::array<double, 3>, 3> joint{};
    // Round 2 (after round 1 committed x1 alone): one draft at most, from q2(.|x1).
    const auto round2 = [&](std::size_t x1) {
        Law out{};
        const Law& p = L.p2[x1];
        const Law& q = L.q2[x1];
        for (std::size_t d = 0; d < 3; ++d) {
            if (q[d] == 0.0) { continue; }
            const float conf = static_cast<float>(mode == Confidence::Drawn ? q[d] : q[best_of(q)]);
            const std::array<float, 1> probabilities{conf};
            const int k = calibrated_draft_length(c, probabilities, 1, per_draft, proposal, verify);
            const Law token = k == 0 ? p : verify_one(p, q, d);
            for (std::size_t x = 0; x < 3; ++x) { out[x] += q[d] * token[x]; }
        }
        return out;
    };
    for (std::size_t d1 = 0; d1 < 3; ++d1) {
        if (L.q1[d1] == 0.0) { continue; }
        for (std::size_t d2 = 0; d2 < 3; ++d2) {
            const double drawn = L.q1[d1] * L.q2[d1][d2];
            if (drawn == 0.0) { continue; }
            std::array<float, 2> probabilities{};
            switch (mode) {
            case Confidence::Pilot: { // sum_x q_T(x) q_1(x) at T = 1, the pilot's rows
                const auto expected = [](const Law& law) { return law[0] * law[0] + law[1] * law[1] + law[2] * law[2]; };
                probabilities = {static_cast<float>(expected(L.q1)), static_cast<float>(expected(L.q2[best_of(L.q1)]))};
                break;
            }
            case Confidence::Drawn:
                probabilities = {static_cast<float>(L.q1[d1]), static_cast<float>(L.q2[d1][d2])};
                break;
            case Confidence::StepMaxima:
                probabilities = {static_cast<float>(L.q1[best_of(L.q1)]), static_cast<float>(L.q2[d1][best_of(L.q2[d1])])};
                break;
            case Confidence::Chained:
            case Confidence::ChainedAll: {
                const auto expected = [](const Law& law) { return law[0] * law[0] + law[1] * law[1] + law[2] * law[2]; };
                probabilities = {static_cast<float>(expected(L.q1)), static_cast<float>(expected(L.q2[d1]))};
                break;
            }
            }
            const int k = mode == Confidence::Chained
                              ? sequential_draft_length(0, 2,
                                                        [&](std::int32_t n, std::int32_t known) {
                                                            return expected_draft_tokens(c, probabilities, n, known, 0.7) /
                                                                   (1.0 + proposal + (n > 0 ? verify : 0.0) + per_draft * n);
                                                        })
                              : calibrated_draft_length(c, probabilities, 2, per_draft, proposal, verify);
            if (k == 0) { // the target's own token, then round 2
                for (std::size_t x1 = 0; x1 < 3; ++x1) {
                    const Law second = round2(x1);
                    for (std::size_t x2 = 0; x2 < 3; ++x2) { joint[x1][x2] += drawn * L.p1[x1] * second[x2]; }
                }
                continue;
            }
            // Position 1: d1 accepted, or replaced (the round ends there: round 2 gives the second token).
            const double accept1 = std::min(1.0, L.p1[d1] / L.q1[d1]);
            const Law r1         = residual(L.p1, L.q1);
            for (std::size_t x1 = 0; x1 < 3; ++x1) {
                if (r1[x1] == 0.0) { continue; }
                const Law second = round2(x1);
                for (std::size_t x2 = 0; x2 < 3; ++x2) { joint[x1][x2] += drawn * (1.0 - accept1) * r1[x1] * second[x2]; }
            }
            // Position 2 after an accepted d1: d2 verified when k = 2 (accepted or replaced), else the target's token.
            const Law second = k >= 2 ? verify_one(L.p2[d1], L.q2[d1], d2) : L.p2[d1];
            for (std::size_t x2 = 0; x2 < 3; ++x2) { joint[d1][x2] += drawn * accept1 * second[x2]; }
        }
    }
    return joint;
}

// The largest difference between the enumerated joint law and p1(x1) p2(x2 | x1).
double law_error(const Laws& L, const std::array<std::array<double, 3>, 3>& joint) {
    double worst = 0.0;
    for (std::size_t x1 = 0; x1 < 3; ++x1) {
        for (std::size_t x2 = 0; x2 < 3; ++x2) {
            worst = std::max(worst, std::abs(joint[x1][x2] - L.p1[x1] * L.p2[x1][x2]));
        }
    }
    return worst;
}

} // namespace

int main() {
    try {
        DraftCalibration c;
        c.reset();
        require(std::abs(c.accept[0] - 0.05) < 1e-12 && std::abs(c.accept[9] - 0.95) < 1e-12, "decile centres");
        require(DraftCalibration::bin(0.0F) == 0 && DraftCalibration::bin(0.999F) == 9 &&
                    DraftCalibration::bin(1.0F) == 9 && DraftCalibration::bin(-1.0F) == 0,
                "probabilities map to deciles 0..9");
        // Confident drafts are all verified; unlikely ones are not; a low draft ends the run.
        const std::vector<float> sure(7, 0.97F), doubtful(7, 0.05F);
        require(calibrated_draft_length(c, sure, 7, 0.31, 0.1) == 7, "seven confident drafts are verified");
        require(calibrated_draft_length(c, doubtful, 7, 0.31, 0.1) == 0, "unlikely drafts are not verified");
        const std::vector<float> broken{0.97F, 0.96F, 0.05F, 0.97F, 0.97F, 0.97F, 0.97F};
        require(calibrated_draft_length(c, broken, 7, 0.31, 0.1) == 2, "a doubtful third draft ends the run");
        require(calibrated_draft_length(c, sure, 3, 0.31, 0.1) == 3, "the length never exceeds `most`");
        // A verify call's fixed cost weighs every drafted round, not the plain one: large enough, even confident
        // drafts are not verified.
        require(calibrated_draft_length(c, sure, 7, 0.31, 0.1, 0.2) == 7, "a small verify cost keeps confident drafts");
        require(calibrated_draft_length(c, sure, 7, 0.31, 0.1, 10.0) == 0, "a verify cost past the drafts' worth");
        // Against the exhaustive choice over a grid of probabilities and costs.
        std::uint32_t state = 7;
        for (int trial = 0; trial < 2000; ++trial) {
            std::vector<float> p(7);
            for (float& v : p) {
                state = state * 1664525U + 1013904223U;
                v     = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
            }
            const double w = 0.1 + 0.05 * (trial % 9), f = 0.05 * (trial % 4);
            const int most = 1 + trial % 7;
            require(calibrated_draft_length(c, p, most, w, f) == brute_force(c, p, most, w, f),
                    "the policy's choice equals the exhaustive one (trial " + std::to_string(trial) + ")");
            // With a verify cost the decile centres can tie two lengths exactly (1 + 0.2 + 0.35 = 1 + 0.55), where
            // the two evaluations' rounding picks either: the chosen length's score must equal the best one's.
            const double v = 0.1 * (trial % 3);
            const int chosen = calibrated_draft_length(c, p, most, w, f, v), best = brute_force(c, p, most, w, f, v);
            require(std::abs(score_of(c, p, chosen, w, f, v) - score_of(c, p, best, w, f, v)) < 1e-12,
                    "with a verify cost, the policy's choice scores as the exhaustive one's (trial " +
                        std::to_string(trial) + ": " + std::to_string(chosen) + " against " + std::to_string(best) + ")");
            // The expected tokens of every prefix, against the direct sum of products.
            for (int k = 0; k <= 9; ++k) {
                double direct = 1.0;
                for (int j = 1; j <= std::min(k, 7); ++j) {
                    double reach = 1.0;
                    for (int i = 0; i < j; ++i) { reach *= c.rate(p[static_cast<std::size_t>(i)], static_cast<std::size_t>(i)); }
                    direct += reach;
                }
                require(std::abs(expected_draft_tokens(c, p, k) - direct) < 1e-12,
                        "expected tokens of a prefix (trial " + std::to_string(trial) + ", k " + std::to_string(k) + ")");
            }
        }
        // Updates: an accepted draft raises its decile, the first rejected lowers its own, later
        // drafts are untouched.
        DraftCalibration u;
        u.reset();
        const std::array<float, 4> probabilities{0.92F, 0.71F, 0.55F, 0.33F};
        u.observe(probabilities, 4, 1, 0.5);
        require(std::abs(u.accept[9] - (0.5 * 0.95 + 0.5)) < 1e-12, "an accepted draft raises its decile");
        require(std::abs(u.accept[7] - 0.5 * 0.75) < 1e-12, "the first rejected draft lowers its decile");
        require(u.accept[5] == 0.55 && u.accept[3] == 0.35, "drafts after the first rejection are untouched");
        u.reset();
        u.observe(probabilities, 2, 2, 0.5);
        require(u.accept[9] > 0.95 && u.accept[7] > 0.75 && u.accept[5] == 0.55,
                "an all-accepted round raises every verified draft's decile and nothing past it");

        // Position groups: drafts of one probability whose early ones are kept more often than their later ones, learned
        // only through each round's first rejection. The pooled rate misses both; the groups' rates find them, and the
        // expected tokens of a whole block follow the realized ones.
        {
            constexpr double kEarly = 0.95, kLate = 0.45;
            const std::vector<float> same(7, 0.85F);
            DraftCalibration pooled, split;
            pooled.reset();
            split.reset();
            split.by_position = true;
            const auto draw = [&state] {
                state = state * 1664525U + 1013904223U;
                return static_cast<double>(state >> 8) / static_cast<double>(1U << 24);
            };
            for (int round = 0; round < 6000; ++round) {
                std::uint32_t kept = 0;
                while (kept < 7 && draw() < (kept < DraftCalibration::kEarlyDrafts ? kEarly : kLate)) { ++kept; }
                pooled.observe(same, 7, kept, 0.05);
                split.observe(same, 7, kept, 0.05);
            }
            double realized = 1.0, reach = 1.0;
            for (std::size_t j = 0; j < 7; ++j) { realized += reach *= j < DraftCalibration::kEarlyDrafts ? kEarly : kLate; }
            const double by_pool = expected_draft_tokens(pooled, same, 7), by_group = expected_draft_tokens(split, same, 7);
            require(std::abs(split.rate(0.85F, 0) - kEarly) < 0.05 && std::abs(split.rate(0.85F, 5) - kLate) < 0.12,
                    "a group's rate follows its own drafts (" + std::to_string(split.rate(0.85F, 0)) + ", " +
                        std::to_string(split.rate(0.85F, 5)) + ")");
            require(std::abs(by_group - realized) < 0.5 * std::abs(by_pool - realized),
                    "the groups predict a block's tokens better than the pool (" + std::to_string(realized) + ": " +
                        std::to_string(by_group) + " against " + std::to_string(by_pool) + ")");
            require(pooled.accept == split.accept, "the pooled rates do not depend on the switch");
            require(split.rate(0.15F, 0) == split.accept[1], "a bin without samples of its own keeps the pooled rate");
            // One sample of its own moves a bin by a thirty-third of the way, not to its value.
            DraftCalibration few;
            few.reset();
            few.by_position = true;
            few.observe(std::array<float, 1>{0.55F}, 1, 0, 0.05);
            require(few.rate(0.55F, 0) > 0.95 * few.accept[5] && few.rate(0.55F, 0) < few.accept[5],
                    "a single rejection barely moves a group");
        }

        // Two-row rounds (dflash2-pairs): two confident rows verify both drafts, two doubtful rows none,
        // and a copy row's whole proposal bounds the width from below.
        const auto sure_row = row_tokens(c, sure, 2, 2), doubtful_row = row_tokens(c, doubtful, 2, 2);
        require(pair_draft_width(sure_row, sure_row, 0, 2, 0.47, 0.1) == 2, "two confident rows verify two drafts");
        require(pair_draft_width(doubtful_row, doubtful_row, 0, 2, 0.47, 0.1) == 0, "two doubtful rows verify none");
        require(pair_draft_width(doubtful_row, copy_tokens(0.9, 2, 2), 2, 2, 0.47, 0.1) == 2,
                "a two-token copy row is verified whole");
        require(pair_draft_width(sure_row, sure_row, 0, 1, 0.47, 0.1) == 1, "the width never exceeds `most`");
        // Against every pair of row lengths: verifying each row's drafts up to the shared width loses
        // nothing, since the padded round costs the same whichever row is shorter.
        for (int trial = 0; trial < 4000; ++trial) {
            std::vector<float> pa(2), pb(2);
            for (float& v : pa) {
                state = state * 1664525U + 1013904223U;
                v     = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
            }
            for (float& v : pb) {
                state = state * 1664525U + 1013904223U;
                v     = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
            }
            const int na = trial % 3, nb = (trial / 3) % 3, most = std::max(na, nb);
            const double w = 0.2 + 0.05 * (trial % 9), f = 0.05 * (trial % 4);
            // Every fourth trial row b is a copy row (fixed extent nb, verified whole).
            const bool copy = trial % 4 == 3;
            const auto ta = row_tokens(c, pa, na, most);
            const auto tb = copy ? copy_tokens(0.5 + 0.1 * (trial % 5), nb, most) : row_tokens(c, pb, nb, most);
            const int least = copy ? nb : 0;
            const int k     = pair_draft_width(ta, tb, least, most, w, f);
            require(k >= least && k <= most, "the width lies in [least, most] (trial " + std::to_string(trial) + ")");
            const double score = (ta[static_cast<std::size_t>(k)] + tb[static_cast<std::size_t>(k)]) / (1.0 + f + w * k);
            const double best  = best_pair_score(ta, 0, na, tb, copy ? nb : 0, nb, w, f);
            require(std::abs(score - best) < 1e-12,
                    "the width's score equals the best pair of row lengths (trial " + std::to_string(trial) + ")");
        }
        // RX-01: the pilot's confidences keep the law at every width the policy picks; the drawn token's and the
        // drawn chain's step maxima skew it (two controls: a test that saw neither could not see the leak).
        {
            Laws L;
            L.p1    = {0.5, 0.3, 0.2};
            L.q1    = {0.6, 0.25, 0.15};
            L.p2[0] = {0.7, 0.2, 0.1};
            L.q2[0] = {0.95, 0.03, 0.02}; // confident after token 0
            L.p2[1] = {0.2, 0.5, 0.3};
            L.q2[1] = {0.4, 0.35, 0.25};  // doubtful after token 1
            L.p2[2] = {0.3, 0.3, 0.4};
            L.q2[2] = {0.34, 0.33, 0.33};
            // Costs: cheap drafts (both drafts paying), a verify call's fixed cost (two drafts or none), dear drafts.
            const std::array<std::array<double, 3>, 3> costs{{{0.05, 0.05, 0.0}, {0.3, 0.1, 0.5}, {2.0, 0.1, 0.0}}};
            for (const auto& cost : costs) {
                const double pilot = law_error(L, sampled_law(L, Confidence::Pilot, cost[0], cost[1], cost[2]));
                require(pilot < 1e-12, "the pilot's confidences keep the sampled law (error " + std::to_string(pilot) +
                                           ", costs " + std::to_string(cost[0]) + " " + std::to_string(cost[2]) + ")");
            }
            for (const auto& cost : {std::array{0.3, 0.1, 0.5}, std::array{0.05, 0.1, 0.0}, std::array{0.45, 0.2, 0.1}}) {
                const double chained = law_error(L, sampled_law(L, Confidence::Chained, cost[0], cost[1], cost[2]));
                require(chained < 1e-12, "a length chosen draft by draft from the drawn chain's confidences keeps the sampled law (error " +
                                             std::to_string(chained) + ")");
            }
            double skewed = 0.0;
            for (const auto& cost : {std::array{0.3, 0.1, 0.5}, std::array{0.05, 0.1, 0.0}, std::array{0.45, 0.2, 0.1}}) {
                skewed = std::max(skewed, law_error(L, sampled_law(L, Confidence::ChainedAll, cost[0], cost[1], cost[2])));
            }
            require(skewed > 1e-3, "the same confidences with a choice from the whole chain skew it (the control sees it)");
            const double drawn = law_error(L, sampled_law(L, Confidence::Drawn, 0.3, 0.1, 0.5));
            const double maxima = law_error(L, sampled_law(L, Confidence::StepMaxima, 0.3, 0.1, 0.5));
            std::printf("RX-01 law error: pilot 0, drawn token %.4f, drawn chain's step maxima %.4f\n", drawn, maxima);
            require(drawn > 1e-3, "the drawn token's confidence skews the law (the control sees the defect)");
            require(maxima > 1e-3, "the drawn chain's step maxima with a whole-chain choice skew it too");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("draft length policy checks passed\n");
    return 0;
}
