// The drafts a round makes and verifies (runtime/speculative/draft_depth.h): against every fixed length and the choice that
// knows the true odds, on drafts whose probabilities are informative but not calibrated; a staged proposal against every
// whole one; bounds, probes, and a stalled round kept out of the cost.

#include "runtime/speculative/draft_depth.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

using infernix::runtime::speculative::DraftDepthPolicy;

namespace {

constexpr int kDrafts = 7, kInformed = -2;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

// Tokens a millisecond over `rounds` rounds of fixed + step * k ms. A draft's acceptance is spread around `mean`, and the
// drafter reports its power `bias` (1: calibrated). depth -1: the policy chooses, kInformed: the length with the most
// expected tokens a millisecond at the true acceptances and costs.
double play(DraftDepthPolicy& policy, DraftDepthPolicy::Request& request, double mean, double bias, double fixed, double step,
            int depth, int rounds) {
    std::mt19937 random(7);
    std::uniform_real_distribution<double> draw(0.0, 1.0);
    double tokens = 0, ms = 0;
    for (int i = 0; i < rounds; ++i) {
        std::array<float, kDrafts> reported{};
        int hits = 0, informed = 0;
        bool alive = true;
        double reach = 1.0, gain = 1.0, top = 1.0 / fixed;
        int at = 0;
        for (auto& p : reported) {
            const double accept = std::pow(draw(random), 1.0 / mean - 1.0); // its expectation is `mean`
            p     = static_cast<float>(std::pow(accept, bias));
            alive = draw(random) < accept && alive;
            hits += alive;
            gain += reach *= accept;
            if (const double rate = gain / (fixed + step * ++at); rate > top) {
                top      = rate;
                informed = at;
            }
        }
        const int k = depth == kInformed ? informed : depth < 0 ? policy.choose(request, reported) : depth;
        require(k >= 0 && k <= kDrafts, "a length outside the proposal");
        const int kept    = std::min(k, hits);
        const double took = fixed + step * k;
        if (depth == -1) { policy.observe(request, reported, k, kept, took); }
        tokens += 1 + kept;
        ms += took;
    }
    return tokens / ms;
}

// The policy's rate over the best fixed length's and over the informed choice's, on the same drafts.
std::pair<double, double> compare(double mean, double bias, double step) {
    DraftDepthPolicy policy;
    DraftDepthPolicy::Request request;
    (void)play(policy, request, mean, bias, 6.0, step, -1, 200);
    const double chosen = play(policy, request, mean, bias, 6.0, step, -1, 4000);
    double best         = 0;
    for (int k = 0; k <= kDrafts; ++k) { best = std::max(best, play(policy, request, mean, bias, 6.0, step, k, 4000)); }
    return {chosen / best, chosen / play(policy, request, mean, bias, 6.0, step, kInformed, 4000)};
}

void test_choice() {
    for (const double mean : {0.3, 0.5, 0.7, 0.9}) {
        for (const double bias : {0.5, 1.0, 2.0}) {
            for (const double step : {0.4, 0.9, 2.0}) {
                const auto [fixed, informed] = compare(mean, bias, step);
                std::printf("mean %.1f bias %.1f step %.1f: %.3f of the best fixed length, %.3f of the informed choice\n", mean,
                            bias, step, fixed, informed);
                require(fixed > 0.98 && informed > 0.95, "a poor choice");
            }
        }
    }
    require(compare(0.5, 1.0, 0.9).first > 1.02, "no gain from the drafts' probabilities");
}

// Tokens a millisecond of a chain that makes `whole` drafts, or (0) stages of 2, 4 and 7 while the policy goes on. Text
// alternates between `easy` and `hard` stretches of 40 rounds. A draft costs 0.25 ms to make, a further stage 0.05 more.
double chain(double easy, double hard, int whole) {
    DraftDepthPolicy policy;
    DraftDepthPolicy::Request request;
    std::mt19937 random(11);
    std::uniform_real_distribution<double> draw(0.0, 1.0);
    double tokens = 0, ms = 0;
    for (int i = 0; i < 6000; ++i) {
        const double mean = i / 40 % 2 ? hard : easy;
        std::array<float, kDrafts> reported{};
        int hits = 0;
        bool alive = true;
        for (auto& p : reported) {
            const double accept = std::pow(draw(random), 1.0 / mean - 1.0);
            p     = static_cast<float>(accept);
            alive = draw(random) < accept && alive;
            hits += alive;
        }
        int made      = whole ? whole : 2;
        double making = 0.25 * made;
        for (const int end : {4, 7}) {
            if (whole || !policy.extend(request, std::span(reported).first(made), end - made, making)) { break; }
            const double stage = 0.25 * (end - made) + 0.05;
            policy.extended(end - made, stage);
            making += stage;
            made = end;
        }
        const auto seen   = std::span(reported).first(made);
        const int k       = policy.choose(request, seen, making);
        const int kept    = std::min(k, hits);
        const double took = 5.2 + 0.8 * k + making;
        policy.observe(request, seen, k, kept, took, making, 2);
        tokens += 1 + kept;
        ms += took;
    }
    return tokens / ms;
}

void test_stages() {
    for (const auto& [easy, hard] : {std::pair{0.95, 0.95}, std::pair{0.8, 0.8}, std::pair{0.5, 0.5}, std::pair{0.3, 0.3},
                                     std::pair{0.95, 0.4}, std::pair{0.9, 0.6}}) {
        double best = 0;
        for (const int whole : {2, 3, 4, 5, 7}) { best = std::max(best, chain(easy, hard, whole)); }
        const double ratio = chain(easy, hard, 0) / best;
        std::printf("easy %.2f hard %.2f: stages %.3f of the best whole proposal\n", easy, hard, ratio);
        require(ratio > (easy == hard ? 0.97 : 1.0), "a poor staged proposal");
    }
}

void test_bounds_and_probes() {
    DraftDepthPolicy policy, poor;
    const DraftDepthPolicy::Request request;
    require(policy.choose(request, {}) == 0, "drafts without a proposal");
    const std::array<float, 3> sure{1.0F, 1.0F, 1.0F}, hopeless{0.0F, 0.0F, 0.0F};
    int probes = 0;
    for (int i = 0; i < 64; ++i) {
        require(policy.choose(request, sure) == 3, "certain drafts left out");
        probes += poor.choose(request, hopeless);
    }
    require(probes == 8, "hopeless drafts probed " + std::to_string(probes) + " times in 64 rounds");
}

void test_fit_and_stalls() {
    DraftDepthPolicy policy;
    DraftDepthPolicy::Request request;
    const std::array<float, 3> odds{0.5F, 0.5F, 0.5F};
    double fixed = -1, step = -1;
    for (int i = 0; i < 40; ++i) { policy.observe(request, odds, 2, 0, 8.0); }
    require(!policy.fit(fixed, step) && fixed == -1 && step == -1, "one length cannot give a slope");
    for (int i = 0; i < 400; ++i) { policy.observe(request, odds, i % 4, 0, 6.0 + i % 4); }
    require(policy.fit(fixed, step) && std::abs(fixed - 6.0) < 0.01 && std::abs(step - 1.0) < 0.01,
            "fit " + std::to_string(fixed) + " + " + std::to_string(step) + " a draft");
    policy.observe(request, odds, 1, 0, 900.0);
    double after = 0, slope = 0;
    require(policy.fit(after, slope) && after == fixed && slope == step, "a stall entered the cost");
}

} // namespace

int main() {
    try {
        test_choice();
        test_stages();
        test_bounds_and_probes();
        test_fit_and_stalls();
        std::puts("PASS draft depth policy");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
