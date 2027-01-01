// The choice between a copy from the request's history and its ordinary round (runtime/speculative/copy_policy.h): no copy
// before an ordinary round is timed, long copies where they are accepted and cheap, none where they are rejected or cost
// more than they give, contexts timed apart, and both rounds still probed while copies win.

#include "runtime/speculative/batch_draft_gate.h"
#include "runtime/speculative/block_copies.h"
#include "runtime/speculative/copy_cooldown.h"
#include "runtime/speculative/copy_policy.h"
#include "runtime/speculative/copy_pressure.h"
#include "runtime/speculative/round_times.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using infernix::runtime::speculative::CopyPolicy;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

// BatchDraftGate: both kinds of round are timed first, the better one by tokens a millisecond follows, the other is still
// timed now and then, row counts are apart, and rejected drafts end the drafting.
void test_batch_gate() {
    using infernix::runtime::speculative::BatchDraftGate;
    // Rounds of `rows` requests with acceptance `p` until the gate settled, then the share that drafted.
    const auto share = [](BatchDraftGate& gate, std::size_t rows, double p, double plain_ms, double drafted_ms) {
        std::array<double, 8> accepts{};
        accepts.fill(p);
        int drafted = 0;
        for (int i = 0; i < 1024; ++i) {
            const bool drafts = gate.choose(std::span(accepts).first(rows));
            gate.observe_round(rows, drafts, drafts ? drafted_ms : plain_ms);
            drafted += drafts;
        }
        return drafted / 1024.0;
    };
    BatchDraftGate gate;
    require(share(gate, 4, 0.7, 20, 26) > 0.97, "drafts that return more than they cost are not made");
    require(share(gate, 3, 0.2, 20, 26) < 0.03, "drafts that cost more than they return are made");
    require(std::abs(gate.cost_ms(4, false) - 20) < 1e-9 && std::abs(gate.cost_ms(4, true) - 26) < 1e-9,
            "a round's cost is not its row count's own");
    // 4 + sum(p) against 4 rows: the break-even acceptance here is 26/20 - 1 = 0.3.
    require(share(gate, 4, 0.35, 20, 26) > 0.97 && share(gate, 4, 0.25, 20, 26) < 0.03, "the break-even point is off");
    // A drafted round that became cheap is found again by the probes.
    const double cheaper = share(gate, 4, 0.25, 20, 21);
    require(cheaper > 0.2, "probes do not find a cost that changed: " + std::to_string(cheaper));
    // One stall does not turn the choice round.
    gate = {};
    (void)share(gate, 2, 0.7, 20, 26);
    gate.observe_round(2, true, 5000);
    const std::array<double, 2> two{0.7, 0.7};
    int kept = 0;
    for (int i = 0; i < 60; ++i) {
        const bool drafts = gate.choose(two);
        gate.observe_round(2, drafts, drafts ? 26 : 20);
        kept += drafts;
    }
    require(kept >= 58, "one stalled round ends the drafting");
    BatchDraftGate::Request request;
    for (int i = 0; i < 200; ++i) { BatchDraftGate::observe_row(request, i % 4 == 0); }
    require(request.accept > 0.15 && request.accept < 0.35, "a request's acceptance is not the share it kept");
    const std::array<double, 1> one{0.0};
    require(gate.choose(one), "a round of one request is not this gate's");
}

// CopyPressure: the long cap needs both warm experts and copies kept whole, and either's loss ends it at once or within a
// few rounds.
void test_pressure() {
    using infernix::runtime::speculative::CopyPressure;
    CopyPressure p(7, 15);
    require(p.cap() == 7, "a cold cache keeps the usual cap");
    for (int i = 0; i < 40; ++i) { p.observe_round(1000, 990); }
    require(p.cap() == 7, "warm experts alone do not lengthen a copy");
    p.observe_copy(7, 7);
    require(p.cap() == 7, "nor does one copy kept whole");
    p.observe_copy(7, 7);
    require(p.cap() == 15, "two do");
    p.observe_copy(15, 3);
    require(p.cap() == 7, "a rejected draft ends it");
    p.observe_copy(7, 7), p.observe_copy(7, 7);
    require(p.cap() == 15, "and two whole copies bring it back");
    p.observe_round(1000, 960); // between the thresholds: no change
    require(p.cap() == 15, "one round near the threshold changes nothing");
    int rounds = 0;
    while (p.cap() == 15 && rounds < 100) { p.observe_round(1000, 700), ++rounds; }
    require(rounds >= 1 && rounds <= 3, "misses end it within three rounds, not " + std::to_string(rounds));
    for (int i = 0; i < 40; ++i) { p.observe_round(1000, 955); }
    require(p.cap() == 7, "it returns only below the lower threshold");
    for (int i = 0; i < 40; ++i) { p.observe_round(1000, 1000); }
    require(p.cap() == 15, "where it does return");
    p.start_request();
    require(p.cap() == 7, "a new request starts at the usual cap");
    p.observe_round(0, 0);
    require(p.miss() < 0.01, "a round that routed nothing is no sample");
    CopyPressure fixed(7, 7);
    for (int i = 0; i < 40; ++i) { fixed.observe_round(10, 10), fixed.observe_copy(7, 7); }
    require(fixed.cap() == 7, "equal caps never change");
}

// One miss rests nothing (an edit), consecutive ones rest twice as long each up to the limit, a kept copy ends it, and
// rounds without a copy count the rest down.
void test_cooldown() {
    using infernix::runtime::speculative::CopyCooldown;
    CopyCooldown rest;
    const auto refused = [&rest] {
        std::uint32_t rounds = 0;
        while (!rest.begin_round()) { ++rounds; }
        return rounds;
    };
    require(refused() == 0, "a new request rests");
    rest.observe(7, 0);
    require(refused() == 0, "a single miss rests the copies");
    std::uint32_t expected = 2;
    for (int miss = 0; miss < 40; ++miss) {
        rest.observe(7, 0);
        require(refused() == expected, "consecutive miss " + std::to_string(miss + 2) + " does not rest " + std::to_string(expected));
        expected = std::min(2 * expected, CopyCooldown::kLongest);
    }
    rest.observe(7, 1);
    rest.observe(7, 0);
    require(refused() == 0, "a kept copy does not end the misses");
    rest.observe(0, 0);
    require(refused() == 0, "a round without copied drafts counts as a miss");

    // Where a copy takes the drafter's round it has to keep what the drafter keeps, or all of its own drafts.
    rest = {};
    rest.observe(63, 3, 14);
    require(refused() == 0, "a single short copy rests the copies");
    rest.observe(63, 13, 14);
    require(refused() == 2, "two copies below the drafter do not rest");
    rest.observe(63, 14, 14);
    rest.observe(63, 3, 14);
    require(refused() == 0, "a copy as good as the drafter does not end the misses");
    rest.observe(5, 5, 14);
    rest.observe(63, 3, 14);
    require(refused() == 0, "a short copy kept whole counts as a miss");
    rest = {};
    rest.observe(7, 1, 0);
    rest.observe(7, 1, 0);
    require(refused() == 0, "without a drafter's mean one kept draft is not enough");

    // A list beside a drafter that keeps fourteen (Qwen3.8-27B, 28 December 2026): the last record matches weakly and goes on with its old
    // values. That a predicted record was kept whole does not let it have the next round, and a miss of one does not rest the copies.
    using infernix::runtime::speculative::NgramMatch;
    NgramMatch copy{.tokens = std::vector<infernix::TokenId>(63, 1), .matched = 31}, record = copy;
    record.record = true;
    rest          = {};
    require(!rest.admits(true, copy, 14.0F) && rest.admits(true, record, 14.0F), "beside a strong drafter a weak copy was let in, or a record was not");
    rest.observe(record, 18, 18, 14);
    require(!rest.admits(true, copy, 14.0F), "a record that was kept let the next weak copy in");
    for (int miss = 0; miss < 3; ++miss) { rest.observe(record, 63, 2, 14); }
    require(refused() == 0, "a record's misses rest the copies");
    record.matched = CopyCooldown::kRecord - 1;
    require(!rest.admits(true, record, 0.0F), "a record was drafted before the ones before it came as predicted");
    rest.observe(copy, 63, 20, 14);
    require(rest.admits(true, copy, 14.0F), "a copy that was worth its round does not let the next one in");

    // Beside a drafter that keeps nearly its whole block, a first copy waits for a long match; behind a good copy any match will do,
    // and a rest holds back all but the long ones.
    rest = {};
    require(rest.admits(true, 12, 8.0F) && !rest.admits(true, 12, 14.0F) && rest.admits(true, 48, 14.0F), "a first copy beside a strong drafter");
    rest.observe(63, 40, 14);
    require(rest.admits(true, 4, 14.0F) && !rest.admits(false, 4, 2.0F) && rest.admits(false, 48, 14.0F), "a copy behind a good one");
    rest.observe(63, 3, 14);
    require(!rest.admits(true, 47, 14.0F) && rest.admits(true, 12, 2.0F), "a copy behind a miss");
}

void test_first_round() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    require(policy.choose(request, 40, 7, 100) == 0, "a copy before any ordinary round was timed");
    policy.observe_ordinary(request, false, 1, 2, 100, 20.0);
    require(policy.choose(request, 40, 0, 100) == 0, "a copy of nothing");
    require(policy.choose(request, 40, 7, 100) == 7, "an accepted cheap copy was not taken whole");
    require(policy.choose(request, 40, 3, 100) == 3, "a copy longer than its source");
    require(policy.choose(request, 40, 7, 5000) == 0, "a context took another context's times");
}

// Copies always rejected: the policy stops taking them.
void test_rejected() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
    int copies = 0;
    for (int i = 0; i < 200; ++i) {
        const int k = policy.choose(request, 20, 7, 100);
        if (k != 0) {
            ++copies;
            policy.observe_copy(request, 20, k, 0, 100, 30.0);
        } else {
            policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
        }
    }
    require(copies > 0 && copies < 20, "rejected copies: " + std::to_string(copies));
}

// A request whose first copies all failed copies again once the ordinary rounds write what the copies offered (an edit that repeats a
// change on every line, once the change is known); offers that stay wrong bring none back.
void test_offers() {
    for (const bool right : {true, false}) {
        CopyPolicy policy;
        CopyPolicy::Request request;
        policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
        const std::vector<std::int32_t> offered{1, 2, 3, 4, 5, 6, 7}, gave = right ? std::vector<std::int32_t>{1, 2} : std::vector<std::int32_t>{1, 9};
        for (int i = 0; i < 60; ++i) {
            if (const int k = policy.choose(request, 20, 7, 100); k != 0) { policy.observe_copy(request, 20, k, 0, 100, 30.0); }
            else { policy.observe_ordinary(request, true, 1, 2, 100, 20.0); }
        }
        require(policy.choose(request, 20, 7, 100) == 0 && policy.choose(request, 20, 7, 100) == 0, "failed copies go on");
        int copies = 0;
        for (int i = 0; i < 200; ++i) {
            copies += policy.choose(request, 20, 7, 100) != 0;
            policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
            policy.observe_offer(request, 20, offered, gave);
        }
        require(right ? copies > 100 : copies == 0, "offers that were " + std::string(right ? "right" : "wrong") + ": " + std::to_string(copies) + " copies");
    }
}

// The same kept with the request until its next search (Inkling 2, Qwen4), against the tokens it has committed by then.
void test_offer_kept() {
    using infernix::runtime::speculative::CopyOffer;
    const std::array<double, 4> prior{0.75, 0.88, 0.93, 0.96};
    constexpr double kWeight = 0.1 * infernix::runtime::speculative::kOfferShare; // an offer's, where a verified copy's is 0.1
    const std::vector<std::int32_t> history{5, 6, 7, 1, 2, 3, 9}, copy{1, 2, 3, 4};
    const auto after = [&](std::size_t at, std::size_t bucket, std::size_t length, bool verified) {
        CopyOffer offer;
        std::array<double, 4> accept = prior;
        offer.put(at, bucket, copy);
        if (verified) { offer.drop(); }
        offer.settle(std::span(history).first(length), accept, 0.1);
        const std::array<double, 4> once = accept;
        offer.settle(history, accept, 0.1); // settled: it counts once
        require(accept == once, "an offer counted twice");
        return accept;
    };
    double three = prior[1];
    for (int j = 0; j < 3; ++j) { three += kWeight * (1.0 - three); }
    require(after(3, 1, 6, false)[1] == three, "three kept drafts");
    require(after(3, 1, 7, false)[1] == three + kWeight * (0.0 - three), "three kept drafts and a wrong one");
    require(after(0, 1, 7, false)[1] == prior[1] + kWeight * (0.0 - prior[1]), "a copy wrong from its first draft counts that draft alone");
    for (const std::size_t at : {std::size_t{7}, std::size_t{40}}) { require(after(at, 1, 7, false) == prior, "nothing written since"); }
    require(after(3, 1, 7, true) == prior, "a verified copy counted again");
    require(after(3, 4, 7, false) == prior, "no such bucket");
    CopyOffer offer;
    std::array<double, 4> accept = prior;
    const std::vector<std::int32_t> wide(CopyOffer::kMost + 9, 3);
    offer.put(0, 0, wide);
    offer.settle(wide, accept, 0.1);
    double most = prior[0];
    for (std::size_t j = 0; j < CopyOffer::kMost; ++j) { most += kWeight * (1.0 - most); }
    require(accept[0] == most, "a copy longer than what is remembered");
}

// Copies always accepted at 1 ms a draft over a 20 ms round: long copies, with both kinds of probe.
void test_accepted() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
    int full = 0, ordinary = 0;
    for (int i = 0; i < 160; ++i) {
        const int k = policy.choose(request, 20, 7, 100);
        if (k == 0) {
            ++ordinary;
            policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
            continue;
        }
        full += k == 7;
        policy.observe_copy(request, 20, k, k, 100, 20.0 + k);
    }
    require(full > 120 && ordinary >= 15 && ordinary <= 25,
            "accepted copies: " + std::to_string(full) + " whole, " + std::to_string(ordinary) + " ordinary rounds");
}

// A verified draft costs nearly a round (every expert misses): an ordinary round of two tokens is faster than any copy.
void test_expensive() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
    for (int k = 1; k <= 7; ++k) { policy.observe_copy(request, 20, k, k, 100, 20.0 + 30.0 * k); }
    require(policy.choose(request, 20, 7, 100) == 0, "a copy slower than the ordinary round was taken");
}

// A tree runs only where its tokens a ms beat the chain's, and the loser is still tried now and then.
void test_trees() {
    using Tree = CopyPolicy::Tree;
    CopyPolicy policy;
    CopyPolicy::Request request;
    require(policy.tree_rate(request, Tree::Copy, 4, 8, 16, 100) == 0 && !policy.take_tree(Tree::Copy, 0, 1),
            "a tree before any round was timed");
    policy.observe_ordinary(request, true, 3, 3, 100, 20.0);
    policy.observe_copy(request, 20, 7, 7, 100, 25.0);
    const auto chain = [&] { return policy.copy_rate(request, 20, 7, 100); };
    const auto tree  = [&] {
        return policy.tree_rate(request, Tree::Copy, CopyPolicy::expected_tokens(request.accept[3], 7), 8, 16, 100);
    };
    require(tree() > 0 && !policy.take_tree(Tree::Copy, tree(), chain()), "an unmeasured wide tree was taken");
    int taken = 0;
    for (int i = 0; i < 400; ++i) {
        if (!policy.take_tree(Tree::Copy, tree(), chain())) { continue; }
        ++taken;
        policy.observe_tree(request, Tree::Copy, 20, 7, 7, 8, 16, 100, 60.0); // slow, and no side path ever wins
    }
    require(taken >= 2 && taken <= 6, "slow trees: " + std::to_string(taken));
    for (int i = 0; i < 40; ++i) { policy.observe_tree(request, Tree::Copy, 20, 7, 2, 8, 16, 100, 26.0); }
    require(request.tree_gain[0] > 2 && policy.take_tree(Tree::Copy, tree(), chain()), "a faster tree was not taken");
    require(request.tree_gain[1] == 1.1, "a copy's tree changed the drafter's");
    const double ordinary = policy.ordinary_rate(request, 100);
    for (int i = 0; i < 40; ++i) { policy.observe_tree(request, Tree::Drafter, 0, 3, 1, 4, 8, 100, 22.0); }
    require(policy.tree_rate(request, Tree::Drafter, request.tokens, 4, 8, 100) > ordinary, "a drafter's tree");
}

// A round that stood for a reason of its own (another program on the card, a machine that slept) neither ends the copies nor makes
// one of their lengths look dear for good; a cost that has really risen is learnt.
void test_stalled_rounds() {
    using infernix::runtime::speculative::round_time;
    static_assert(round_time(90, 0, true) == 90 && round_time(29, 10, false) == 29);
    static_assert(round_time(900, 10, false) == 30 && round_time(900, 10, true) == 10);
    const auto copies = [](CopyPolicy& policy, CopyPolicy::Request& request) {
        int taken = 0;
        for (int i = 0; i < 80; ++i) {
            const int k = policy.choose(request, 20, 7, 100);
            if (k == 0) {
                policy.observe_ordinary(request, true, 3, 3, 100, 20.0);
            } else {
                ++taken;
                policy.observe_copy(request, 20, k, k, 100, 25.0);
            }
        }
        return taken;
    };
    for (const bool first : {true, false}) { // the length's first time, or one of many
        CopyPolicy policy;
        CopyPolicy::Request request;
        policy.observe_ordinary(request, true, 3, 3, 100, 20.0);
        for (int i = 0; i < (first ? 0 : 20); ++i) { policy.observe_copy(request, 20, 7, 7, 100, 25.0); }
        const double before = first ? 0 : policy.copy_rate(request, 20, 7, 100);
        for (int k = first ? 1 : 7; k <= 7; ++k) { policy.observe_copy(request, 20, k, k, 100, 4000.0); }
        require(first || policy.copy_rate(request, 20, 7, 100) > 0.7 * before, "one stalled copy round moved the mean by more than a quarter");
        const int taken = copies(policy, request);
        require(taken >= 60, "copies after a stalled round: " + std::to_string(taken) + " of 80");
    }
    {
        CopyPolicy policy;
        CopyPolicy::Request request;
        for (int i = 0; i < 20; ++i) { policy.observe_ordinary(request, true, 3, 3, 100, 20.0); }
        const double before = policy.ordinary_rate(request, 100);
        policy.observe_ordinary(request, true, 3, 3, 100, 4000.0);
        require(policy.ordinary_rate(request, 100) > 0.7 * before, "one stalled ordinary round");
        for (int i = 0; i < 40; ++i) { policy.observe_ordinary(request, true, 3, 3, 100, 200.0); }
        require(std::abs(policy.ordinary_rate(request, 100) - 3.0 / 200) < 0.1 * 3.0 / 200, "a cost that rose tenfold was not learnt");
    }
}

// Rounds of two requests: one's copy is worth the round only where it gives more than the other loses by it, the deeper round only
// where the copies reach it, and the rounds are timed by their depth.
void test_two_rows() {
    {
        CopyPolicy policy, single;
        CopyPolicy::Request shorter, longer, control;
        for (int i = 0; i < 9; ++i) {
            const double ms = i == 8 ? 20 : 10;
            CopyPolicy::observe_ordinary_row(shorter, true, 1);
            CopyPolicy::observe_ordinary_row(longer, false, 4);
            policy.observe_ordinary_time(4, 1000, ms);
            single.observe_ordinary(control, true, 4, 1, 1000, ms);
        }
        require(std::abs(policy.ordinary_rate(shorter, 1000) - 1 / 11.25) < 1e-9 &&
                std::abs(policy.ordinary_rate(longer, 1000) - 4 / 11.25) < 1e-9 &&
                policy.copy_rate(shorter, 20, 7, 1000) == single.copy_rate(control, 20, 7, 1000),
                "pair timing uses one physical width and independent token counts");
    }
    constexpr std::array<int, 3> kDepths{2, 4, 7};
    // `rounds` rounds of two rows whose copies are kept with `kept` tokens each (-1: the row has none). An ordinary round gives
    // `ordinary` tokens a row in 20 ms, a copy round takes 20 ms and `step` more a draft. The tokens a millisecond.
    const auto rate = [&](std::array<int, 2> kept, int ordinary, double step, int rounds) {
        CopyPolicy policy;
        std::array<CopyPolicy::Request, 2> requests;
        std::array<int, 8> chosen{};
        double tokens = 0, ms = 0;
        for (int r = 0; r < rounds; ++r) {
            std::array<CopyPolicy::Row, 2> rows{};
            for (std::size_t i = 0; i < 2; ++i) { rows[i] = {&requests[i], 20, kept[i] < 0 ? 0 : 7}; }
            const int depth = policy.choose(rows, kDepths, 1000);
            require(depth == 0 || std::ranges::find(kDepths, depth) != kDepths.end(), "a depth without a graph");
            ++chosen[static_cast<std::size_t>(depth)];
            const double took = depth == 0 ? 20 : 20 + step * depth;
            for (std::size_t i = 0; i < 2; ++i) {
                const int accepted = kept[i] < 0 ? 0 : std::min(depth, kept[i]);
                tokens += depth == 0 ? ordinary : 1 + accepted;
                if (depth == 0) {
                    CopyPolicy::observe_ordinary_row(requests[i], kept[i] >= 0, ordinary);
                } else {
                    CopyPolicy::observe_kept(requests[i], 20, kept[i] < 0 ? 0 : depth, accepted);
                }
            }
            if (depth != 0) { policy.observe_copy_time(depth, 1000, took); }
            else { policy.observe_ordinary_time(0, 1000, took); }
            ms += took;
        }
        return std::pair{tokens / ms, chosen};
    };
    const auto [both, both_chosen] = rate({7, 7}, 1, 2, 800);
    require(both_chosen[7] > 550 && both > 0.35, "two whole copies are not verified whole");
    const auto [one, one_chosen] = rate({7, -1}, 1, 2, 800);
    require(one_chosen[7] > 550 && one > 0.22, "one row's copy is not taken where the other gives one token anyway");
    // Both rows draft well without copies: 4 tokens each against 8 and 1 in a longer round.
    const auto [drafted, drafted_chosen] = rate({7, -1}, 4, 2, 800);
    require(drafted_chosen[0] > 700 && drafted > 0.39, "a copy for one row takes the other's drafts away");
    require(rate({2, 2}, 1, 4, 800).first > 0.15, "copies kept for two tokens cost what they give");
    CopyPolicy policy;
    CopyPolicy::Request request;
    const std::array<CopyPolicy::Row, 2> none{CopyPolicy::Row{&request, 0, 0}, CopyPolicy::Row{&request, 0, 0}};
    policy.observe_ordinary(request, false, 0, 1, 1000, 20);
    require(policy.choose(none, kDepths, 1000) == 0, "a round without a copy copies");
}

// Blocks: none before two whole copies, whole ones grow, one that ends early makes way for copy rounds, and blocks slower than the copies
// rest longer each time.
void test_blocks() {
    using infernix::runtime::speculative::BlockCopies;
    // A text whose copies run `run` tokens and then miss one, reprinted for `total` tokens. A copy round of 16 columns takes 8 ms, a
    // block `block_ms` and as much again when it ends early. The tokens a millisecond, and the blocks.
    const auto reprint = [](int run, double block_ms, int total) {
        BlockCopies policy;
        double ms = 0;
        int done = 0, blocks = 0, left = run;
        while (done < total) {
            const int drafts = policy.ready() ? policy.length(127) : 0;
            const int offered = drafts != 0 ? drafts : 15, kept = std::min(offered, left);
            left -= kept + 1;
            if (left < 0) { left = run; }
            done += kept + 1;
            const double took = drafts == 0 ? 8.0 : kept == offered ? block_ms : 2 * block_ms;
            ms += took;
            if (drafts != 0) {
                ++blocks;
                policy.observe_block(drafts, kept);
                policy.observe_block_time(took);
            } else {
                policy.observe_copy(15, kept, 15);
                if (kept == 15) { policy.observe_copy_time(16, took); }
            }
        }
        return std::pair{done / ms, blocks};
    };
    const auto [whole, whole_blocks] = reprint(100000, 14, 20000);
    require(whole > 8.5 && whole_blocks > 150, "a whole reprint is not verified in blocks: " + std::to_string(whole));
    const auto [edits, edit_blocks] = reprint(400, 14, 40000);
    require(edits > 3.0 && edit_blocks > 100, "blocks between scattered edits give too little: " + std::to_string(edits));
    // Blocks that cost more a token than copy rounds: nearly none after the first ones, and what they cost is small.
    const auto [dear, dear_blocks] = reprint(100000, 80, 40000);
    require(dear > 1.85 && dear_blocks < 20, "dear blocks go on: " + std::to_string(dear_blocks));
    BlockCopies policy;
    require(!policy.ready() && policy.length(40) == 0 && policy.length(127) == 63, "the first block");
    policy.observe_copy(15, 15, 15);
    require(!policy.ready(), "one whole copy is no reprint");
    policy.observe_copy(15, 15, 15);
    require(policy.ready(), "two whole copies are");
    policy.observe_copy(7, 7, 15);
    require(!policy.ready(), "a short copy ends the run");
}

void test_expected_tokens() {
    require(CopyPolicy::expected_tokens(1.0, 7) == 8.0 && CopyPolicy::expected_tokens(0.0, 7) == 1.0 &&
                std::abs(CopyPolicy::expected_tokens(0.5, 2) - 1.75) < 1e-12,
            "expected tokens");
}

} // namespace

int main() {
    try {
        test_cooldown();
        test_pressure();
        test_batch_gate();
        test_first_round();
        test_rejected();
        test_offers();
        test_offer_kept();
        test_accepted();
        test_expensive();
        test_trees();
        test_stalled_rounds();
        test_two_rows();
        test_blocks();
        test_expected_tokens();
        std::puts("PASS copy policy");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
