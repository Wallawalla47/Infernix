// What a round verifies. The tree of a lane (program/draft_tree.h) against every path of its lattice, copies beside and past the
// drafter's candidates, penalties and limits, and what a lane learns from a round. The round (program/draft_policy.h): its call
// and rows against every split of them, a lane's first proposals, the lanes left out and tried again, the ranked positions, and times
// that follow the rounds.

#include "models/muse_glimmer/program/draft_policy.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infernix::models::muse_glimmer;
using infernix::TokenId;
constexpr std::uint32_t kC = Lattice::kCandidates;

void require(bool condition, const std::string& what) {
    if (!condition) { throw std::runtime_error(what); }
}
bool near(double a, double b, double by = 1e-4) { return std::abs(a - b) <= by * std::max(1.0, std::abs(b)); }

// A lattice whose step i's candidates are tokens 100 (i + 1) + c.
struct Laws {
    std::uint32_t depth;
    std::vector<TokenId> ids;
    std::vector<float> law;
    explicit Laws(std::uint32_t steps) : depth(steps), ids(steps * kC), law(steps * kC * kC) {
        for (std::uint32_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<TokenId>(100 * (i / kC + 1) + i % kC); }
    }
    float& at(std::uint32_t step, std::uint32_t before, std::uint32_t c) { return law[(step * kC + before) * kC + c]; }
    [[nodiscard]] Lattice view() const { return {ids.data(), law.data(), depth}; }
};

Laws random_laws(std::uint32_t depth, double sharp, std::uint32_t seed) {
    std::mt19937 random(seed);
    Laws out(depth);
    for (std::uint32_t row = 0; row < depth * kC; ++row) {
        double total = 0;
        for (std::uint32_t c = 0; c < kC; ++c) { total += out.law[row * kC + c] = static_cast<float>(std::exp(sharp * (static_cast<double>(random()) / 4294967296.0))); }
        for (std::uint32_t c = 0; c < kC; ++c) { out.law[row * kC + c] /= static_cast<float>(total); }
    }
    return out;
}
// Every step's first candidate has law `sure`, the others the rest.
Laws steady_laws(std::uint32_t depth, double sure) {
    Laws out(depth);
    for (std::size_t i = 0; i < out.law.size(); ++i) { out.law[i] = static_cast<float>(i % kC == 0 ? sure : (1 - sure) / (kC - 1)); }
    return out;
}

// What holds of any tree: parents first, siblings apart, likelier nodes first, reaches that add up.
void check_shape(const DraftTree& tree, const DraftTree::Source& source) {
    require(tree.size() >= 1 && tree.size() <= source.nodes && tree.node(0).token == source.anchor, "a tree beyond its columns, or without its root");
    double tokens = 1, last = 1;
    std::set<std::pair<std::uint32_t, TokenId>> seen;
    std::vector<double> children(tree.size());
    for (std::uint32_t n = 1; n < tree.size(); ++n) {
        const auto& node = tree.node(n);
        require(node.parent < n && node.depth == tree.node(node.parent).depth + 1 && node.depth <= source.depth, "a node before its parent, or too deep");
        require(seen.insert({node.parent, node.token}).second, "a token twice after one node");
        require(node.reach <= last + 1e-6 && node.reach >= DraftTree::kLeast, "nodes out of order");
        last = node.reach;
        children[node.parent] += node.reach;
        tokens += node.reach;
        require(near(tree.expected(n + 1), tokens), "a tree's tokens are not its nodes'");
        std::array<std::uint8_t, DraftTree::kMost> path{};
        tree.path(n, path);
        require(path[0] == 0 && path[node.depth] == n && path[node.depth - 1U] == node.parent, "a node's path");
    }
    for (std::uint32_t n = 0; n < tree.size(); ++n) { require(children[n] <= tree.node(n).reach * (1 + 1e-4), "a node's children exceed it"); }
}

void best_trees() {
    auto tree = std::make_unique<DraftTree>();
    const LawRecord record;
    std::size_t branched = 0;
    for (std::uint32_t seed = 0; seed < 40; ++seed) {
        const std::uint32_t depth = 1 + seed % 4;
        const Laws laws           = random_laws(depth, 2.0 + seed % 9 * 1.5, seed);
        // Every path of the lattice worth a column.
        std::vector<double> all;
        const std::function<void(std::uint32_t, std::uint32_t, double)> walk = [&](std::uint32_t step, std::uint32_t before, double reach) {
            for (std::uint32_t c = 0; step < depth && c < kC; ++c) {
                const double next = reach * laws.law[(step * kC + before) * kC + c];
                if (next < DraftTree::kLeast) { continue; }
                all.push_back(next);
                walk(step + 1, c, next);
            }
        };
        walk(0, 0, 1);
        std::ranges::sort(all, std::greater<>());
        for (const std::uint32_t nodes : {2U, 9U, 64U}) {
            const DraftTree::Source source{.anchor = 7, .lattice = laws.view(), .nodes = nodes};
            tree->build(source, record);
            check_shape(*tree, source);
            const std::size_t kept = std::min<std::size_t>(nodes - 1, all.size());
            double tokens          = 1;
            for (std::size_t i = 0; i < kept; ++i) { tokens += all[i]; }
            // A node at the threshold may fall on either side of it.
            require(std::abs(static_cast<double>(tree->size()) - 1 - static_cast<double>(kept)) <= 1 && std::abs(tree->expected(nodes) - tokens) < 0.0101,
                    "a tree is not the best of its size");
            std::vector<std::uint32_t> own(tree->size());
            for (std::uint32_t n = 1; n < tree->size(); ++n) { branched += ++own[tree->node(n).parent] == 2 ? 1 : 0; }
        }
    }
    require(branched > 40, "the cases hold no branches");
    { // the drafts' own order, and what a shallower tree of them has
        const Laws laws = steady_laws(15, 0.9);
        tree->build({.anchor = 1, .lattice = laws.view(), .nodes = 16}, record);
        double chain = 1, three = 1;
        for (int i = 1; i <= 15; ++i) { chain += std::pow(0.9, i), three += i <= 3 ? std::pow(0.9, i) : 0; }
        require(near(tree->expected(16), chain) && tree->node(15).depth == 15 && !tree->node(15).side, "sure drafts are not a chain");
        require(near(tree->expected(16, 3), three) && near(tree->expected(2, 3), 1.9), "a shallower tree's tokens");
        const DraftTree::Source narrow{.anchor = 1, .lattice = laws.view(), .depth = 4};
        tree->build(narrow, record);
        check_shape(*tree, narrow);
        tree->build({.anchor = 1, .lattice = laws.view(), .depth = 0}, record);
        require(tree->size() == 1, "a lane without room drafts");
    }
}

void copied_trees() {
    auto tree = std::make_unique<DraftTree>();
    const LawRecord record;
    std::vector<TokenId> text(63), other(63);
    for (std::size_t i = 0; i < text.size(); ++i) { text[i] = static_cast<TokenId>(5000 + i), other[i] = static_cast<TokenId>(i < 2 ? 5000 + i : 6000 + i); }
    { // a copy alone
        const std::array<TreeCopy, 1> copies{TreeCopy{.tokens = text, .rate = 0.96}};
        const DraftTree::Source source{.anchor = 1, .copies = copies};
        tree->build(source, record);
        check_shape(*tree, source);
        double tokens = 1;
        for (int i = 1; i <= 63; ++i) { tokens += std::pow(0.96, i); }
        require(tree->size() == 64 && near(tree->expected(64), tokens, 1e-3), "a sure copy is not verified whole");
        for (std::uint32_t n = 1; n < 64; ++n) { require(tree->node(n).token == text[n - 1] && tree->node(n).copy == 0 && tree->node(n).law < 0, "a copy's nodes"); }
    }
    { // The parent draws a predicted end. A different continuation remains useful.
        const std::array<TreeCopy, 2> copies{TreeCopy{.tokens = text, .rate = 0.7}, TreeCopy{.tokens = other, .rate = 0.7}};
        tree->build({.anchor = 1, .stop = text[2], .copies = copies}, record);
        require(tree->size() > 3 && tree->node(3).token == other[2], "a stop displaced a continuing branch");
        tree->build({.anchor = 1, .stop = text[0], .copies = copies}, record);
        require(tree->size() == 1, "draft past a predicted end");
    }
    { // two that part after two tokens: one path, then the second where the first is wrong
        const std::array<TreeCopy, 2> copies{TreeCopy{.tokens = text, .rate = 0.7}, TreeCopy{.tokens = other, .rate = 0.7}};
        const DraftTree::Source source{.anchor = 1, .copies = copies, .second = 0.5};
        tree->build(source, record);
        check_shape(*tree, source);
        bool found = false;
        for (std::uint32_t n = 1; n < tree->size(); ++n) {
            const auto& node = tree->node(n);
            if (node.depth <= 2) { require(node.copies == 3, "two copies of the same text are not one path"); }
            if (node.depth != 3 || node.token != other[2]) { continue; }
            found = true;
            require(node.copy == 1 && node.side && near(node.reach, 0.7 * 0.7 * 0.3 * 0.5), "a second copy's rate");
        }
        require(found, "a second copy is not verified");
    }
    { // beside the drafter: both for the same token, and against each other
        Laws laws       = steady_laws(4, 0.8);
        laws.ids[0]     = text[0]; // the drafter's first choice is the copy's
        laws.ids[kC]    = 9999;    // its second is not
        const std::array<TreeCopy, 1> copies{TreeCopy{.tokens = text, .rate = 0.9}};
        const DraftTree::Source source{.anchor = 1, .lattice = laws.view(), .copies = copies};
        tree->build(source, record);
        check_shape(*tree, source);
        const auto& first = tree->node(1);
        require(first.token == text[0] && first.rank == 0 && first.copy == 0 && near(first.law, 0.8), "a token both propose");
        const double both = 0.9 * 0.8 / (0.9 * 0.8 + 0.1 * 0.2), alone = 0.9 * 0.02 / (0.9 * 0.02 + 0.1 * 0.98);
        require(near(first.reach, both), "two sources of one token");
        double copy = 0, drafted = 0;
        for (std::uint32_t n = 1; n < tree->size(); ++n) {
            if (tree->node(n).parent != 1) { continue; }
            if (tree->node(n).token == text[1]) { copy = tree->node(n).reach; }
            if (tree->node(n).token == 9999) { drafted = tree->node(n).reach; }
        }
        require(near(copy, both * alone) && near(drafted, both * (1 - alone) * 0.8), "a copy the drafter does not know");
        // Where the copy has left the candidates it goes on alone.
        bool alone_on = false;
        for (std::uint32_t n = 1; n < tree->size(); ++n) { alone_on = alone_on || (tree->node(n).token == text[2] && near(tree->node(n).reach, both * alone * 0.9)); }
        require(alone_on, "a copy does not go on past a token outside the candidates");
    }
    { // past the drafter's block
        const Laws laws = steady_laws(3, 0.95);
        const DraftTree::Source source{.anchor = 1, .lattice = laws.view()};
        int asked = 0;
        tree->build(source, record, [&](const DraftTree& built, std::uint32_t node) {
            ++asked;
            require(built.node(node).depth == 3 && built.node(node).rank == 0, "a copy continues an unlikely path");
            return TreeCopy{.tokens = std::span(text).first(5), .rate = 0.9};
        });
        check_shape(*tree, source);
        std::uint32_t deepest = 0;
        for (std::uint32_t n = 1; n < tree->size(); ++n) { deepest = std::max<std::uint32_t>(deepest, tree->node(n).depth); }
        require(asked == 1 && deepest == 8 && tree->copies().size() == 1 && tree->copies()[0].depth == 3, "a copy past the drafter's block");
        tree->build({.anchor = 1, .lattice = steady_laws(3, 0.3).view()}, record, [&](const DraftTree&, std::uint32_t) { return ++asked, TreeCopy{}; });
        require(asked == 1, "an unlikely path looks for a copy");
    }
}

void learning() {
    LawRecord record;
    require(near(record.corrected(0.5), 0.5), "a law is not believed at first");
    for (int i = 0; i < 400; ++i) { record.observe(0.55, i % 4 == 0); }
    require(std::abs(record.corrected(0.55) - 0.25) < 0.08 && near(record.corrected(0.95), 0.95), "a law's record");
    for (int i = 0; i < 400; ++i) { record.observe(0.01, i % 20 == 0); }
    require(record.corrected(0.01) > 0.025 && record.corrected(1.0) <= 0.999, "a rare candidate's record");

    auto tree = std::make_unique<DraftTree>();
    DraftHistory lane;
    std::vector<TokenId> text(12), other(12);
    for (std::size_t i = 0; i < text.size(); ++i) { text[i] = static_cast<TokenId>(50 + i), other[i] = static_cast<TokenId>(80 + i); }
    const std::size_t bucket = DraftHistory::copy_bucket(20);
    require(bucket == 3 && DraftHistory::copy_bucket(4) == 0 && DraftHistory::copy_bucket(15) == 2, "a match's bucket");
    const auto round = [&](const std::vector<TokenId>& draws) { // the walk of a round whose target draws these
        const std::array<TreeCopy, 2> copies{TreeCopy{.tokens = text, .rate = lane.copies[bucket], .bucket = static_cast<std::uint8_t>(bucket)},
                                             TreeCopy{.tokens = other, .rate = lane.copies[bucket], .bucket = static_cast<std::uint8_t>(bucket)}};
        tree->build({.anchor = 1, .copies = copies, .second = lane.second}, lane.laws);
        std::vector<std::uint8_t> path{0};
        for (std::size_t d = 0; d + 1 < draws.size(); ++d) {
            for (std::uint32_t n = 1; n < tree->size(); ++n) {
                if (tree->node(n).parent == path.back() && tree->node(n).token == draws[d]) {
                    path.push_back(static_cast<std::uint8_t>(n));
                    break;
                }
            }
            if (path.size() != d + 2) { break; }
        }
        lane.learn(*tree, tree->size(), path, std::span(draws).first(path.size()));
        return path.size();
    };
    std::vector<TokenId> follows(text);
    follows.push_back(7);
    const double before = lane.copies[bucket];
    require(round(follows) == 13 && lane.copies[bucket] > before && lane.second == 0.5, "an accepted copy");
    const double good = lane.copies[bucket];
    (void)round({3, 0});
    require(lane.copies[bucket] < good && lane.copies[bucket] > 0.85 && lane.copies[0] == 0.75, "one rejection");
    lane.copies[bucket] = 0.6; // so that the second copy is worth its columns
    (void)round({3, 0});
    const double second = lane.second;
    require(second < 0.5, "a second copy's rejection");
    std::vector<TokenId> elsewhere(other);
    elsewhere.push_back(7);
    lane.copies[bucket] = 0.6;
    require(round(elsewhere) > 2 && lane.second > second, "a second copy's acceptance");
    for (int i = 0; i < 80; ++i) { (void)round({3, 0}); }
    require(lane.copies[bucket] < 0.05, "a rejected copy keeps its rate");
}

// Which copy is the better one is the order of the lane's copies, whatever order the drafter's law ranks their tokens in.
void copy_roles() {
    auto tree = std::make_unique<DraftTree>();
    const std::array<TokenId, 2> better{10, 20}, worse{11, 20};
    const std::array<TokenId, 2> shared_better{5, 10}, shared_worse{5, 11};
    for (const bool shared : {false, true}) {       // the copies part at the root, or after a token both have
        for (const bool reversed : {false, true}) { // the worse copy's node ranks first
            Laws laws(shared ? 2 : 1);
            const std::uint32_t step = shared ? 1 : 0;
            if (shared) { laws.ids[0] = 5, laws.at(0, 0, 0) = 0.9F; }
            laws.ids[step * kC] = 10, laws.ids[step * kC + 1] = 11;
            laws.at(step, 0, 0) = reversed ? 0.1F : 0.6F;
            laws.at(step, 0, 1) = reversed ? 0.9F : 0.4F;
            for (const TokenId target : {TokenId{10}, TokenId{11}}) {
                for (const bool cut : {false, true}) { // only the first of the two is verified
                    DraftHistory lane;
                    const std::array<TreeCopy, 2> copies{
                        TreeCopy{.tokens = shared ? std::span(shared_better) : std::span(better), .rate = lane.copies[1], .bucket = 1},
                        TreeCopy{.tokens = shared ? std::span(shared_worse) : std::span(worse), .rate = lane.copies[0], .bucket = 0}};
                    tree->build({.anchor = 1, .lattice = laws.view(), .copies = copies, .second = lane.second}, lane.laws);
                    const std::uint32_t first = shared ? 2 : 1; // the first of the two nodes where the copies differ
                    require(tree->node(first).token == (reversed ? 11 : 10), "the case's order");
                    std::vector<std::uint8_t> path{0};
                    std::vector<TokenId> drawn;
                    if (shared) { path.push_back(1), drawn.push_back(5); }
                    drawn.push_back(target);
                    lane.learn(*tree, cut ? first + 1 : tree->size(), path, drawn);
                    const bool saw_better = !cut || !reversed, saw_worse = !cut || reversed;
                    double rate = 0.88;
                    if (shared) { rate += (1 - rate) / 16; } // the token both have is the better copy's
                    if (saw_better) { rate += ((target == 10 ? 1 : 0) - rate) / 16; }
                    const double second = saw_worse && target == 11 ? 0.5 + 0.5 / 16 : 0.5;
                    require(near(lane.copies[1], rate) && lane.copies[0] == 0.75 && near(lane.second, second),
                            std::string("a copy's role follows its rank: shared ") + std::to_string(shared) + " reversed " +
                                std::to_string(reversed) + " target " + std::to_string(target) + " cut " + std::to_string(cut));
                }
            }
        }
    }
}

// ---- the round

DraftPolicy policy(double proposal, double column, std::uint32_t lanes = 8, double deeper = 0) {
    std::vector<std::uint32_t> rows;
    for (std::uint32_t n = 2; n <= std::min(32U, 16 * lanes); n *= 2) { rows.push_back(n); }
    DraftPolicy p(rows, lanes);
    for (std::uint32_t b = 1; b <= lanes; ++b) {
        p.seed(DraftPolicy::plain(b), 10 + column * b);
        for (std::size_t d = 0; d < kDraftDepths.size(); ++d) { p.seed(DraftPolicy::proposal(b, d), proposal + deeper * kDraftDepths[d]); }
    }
    for (std::size_t s = 0; s < rows.size(); ++s) { p.seed(DraftPolicy::tree(s), 10 + column * kRowColumns * rows[s]); }
    return p;
}
// The rows of a chain of drafts, each accepted at `rate`.
RowTokens falling(double rate) {
    RowTokens out{};
    double tokens = 1, reach = 1;
    for (std::uint32_t c = 1; c < kMaxLaneColumns; ++c) {
        reach *= c <= 15 ? rate : 0;
        tokens += reach;
        if (c % kRowColumns == kRowColumns - 1) { out[c / kRowColumns] = tokens; }
    }
    return out;
}
DraftHistory seasoned(double rate) { // a lane whose proposals promised so much
    DraftHistory out;
    out.proposals = 100;
    out.promised.fill(falling(rate));
    return out;
}

void calls() {
    std::size_t plain = 0, trees = 0, uneven = 0;
    for (const double column : {0.01, 0.07, 0.4, 3.0}) {
        for (const std::uint32_t batch : {1U, 2U, 3U}) {
            for (std::uint32_t kind = 0; kind < 6; ++kind) {
                const DraftPolicy p = policy(2, column, batch);
                std::vector<RowTokens> lanes;
                for (std::uint32_t r = 0; r < batch; ++r) { lanes.push_back(falling(std::array{0.97, 0.8, 0.15, 0.6}[(kind + r * (1 + kind / 4)) % 4])); }
                const auto got = p.choose(lanes, 3, 100);
                double best    = batch / (3 + 10 + column * batch);
                for (const std::uint32_t rows : p.rows()) { // every split of every call
                    std::vector<std::uint32_t> of(batch, 1);
                    for (;;) {
                        const std::uint32_t total = [&] { std::uint32_t t = 0; for (const auto n : of) { t += n; } return t; }();
                        double tokens = 0;
                        for (std::uint32_t r = 0; r < batch; ++r) { tokens += lanes[r][of[r] - 1]; }
                        if (total <= rows) { best = std::max(best, tokens / (3 + 10 + column * kRowColumns * rows)); }
                        std::uint32_t r = 0;
                        while (r < batch && ++of[r] > kMaxLaneRows) { of[r++] = 1; }
                        if (r == batch) { break; }
                    }
                }
                double tokens = 0, time = 3 + 10 + column * batch;
                if (got.plain) {
                    tokens = batch, ++plain;
                } else {
                    std::uint32_t total = 0;
                    for (std::uint32_t r = 0; r < batch; ++r) {
                        require(got.rows[r] >= 1 && got.rows[r] <= kMaxLaneRows, "a lane without a row, or with too many");
                        tokens += lanes[r][got.rows[r] - 1], total += got.rows[r], uneven += got.rows[r] != got.rows[0] ? 1 : 0;
                    }
                    require(total <= p.rows()[got.shape], "more rows than the call has");
                    time = 3 + 10 + column * kRowColumns * p.rows()[got.shape], ++trees;
                }
                require(near(tokens / time, best, 1e-9), "the chosen call is not the fastest");
            }
        }
    }
    require(plain != 0 && trees != 0 && uneven != 0, "the cases do not cover every choice");
    DraftPolicy p = policy(2, 3.0, 2);
    p.force(8);
    const std::array<RowTokens, 2> none{plain_rows(), plain_rows()};
    require(!p.choose(none, 0, 0).plain && p.rows()[p.choose(none, 0, 0).shape] >= 8, "a forced tree call");
}

void proposals() {
    using Lane = DraftPolicy::Lane;
    { // a lane's first rounds propose; then a slower drafter waits 2, 4, 8, 16 and 16 rounds
        DraftPolicy p = policy(20, 1, 1);
        DraftHistory lane;
        const auto proposes = [&] {
            Lane row{.history = &lane};
            const bool out = p.plan({&row, 1}, 0).proposes;
            require(out == row.proposes, "a round's proposal is its lanes'");
            if (out) { ++lane.proposals, lane.promised.fill(falling(0.05)); }
            return out;
        };
        for (std::uint32_t i = 0; i < DraftPolicy::kTrial; ++i) { require(proposes(), "a lane's first rounds must propose"); }
        for (const std::uint32_t wait : {2U, 4U, 8U, 16U, 16U}) {
            for (std::uint32_t i = 0; i < wait; ++i) { require(!proposes(), "a slower proposal was made"); }
            require(proposes(), "the drafter is never tried again");
        }
        lane.promised.fill(falling(0.99));
        DraftPolicy fast = policy(2, 0.07, 1);
        Lane row{.history = &lane};
        require(fast.plan({&row, 1}, 0).proposes && lane.wait == DraftPolicy::kFirstWait, "a drafter that pays is used");
    }
    { // a lane whose drafts pay for none of a proposal's time stays out; the others go on
        DraftPolicy p(std::vector<std::uint32_t>{2, 4, 8, 16, 32}, 4);
        for (std::uint32_t b = 1; b <= 4; ++b) {
            p.seed(DraftPolicy::plain(b), 10);
            for (std::size_t d = 0; d < 3; ++d) { p.seed(DraftPolicy::proposal(b, d), 1 + 2.0 * b); }
        }
        for (std::size_t s = 0; s < 5; ++s) { p.seed(DraftPolicy::tree(s), 10.5 + s * 0.5); }
        std::array<DraftHistory, 4> own{seasoned(0.9), seasoned(0.02), seasoned(0.85), seasoned(0.9)};
        std::array<Lane, 4> lanes{};
        for (std::size_t r = 0; r < 4; ++r) { lanes[r].history = &own[r]; }
        lanes[3] = {}; // one the drafter drafts nothing for
        require(p.plan(lanes, 0).proposes && lanes[0].proposes && !lanes[1].proposes && lanes[2].proposes && !lanes[3].proposes, "a hopeless lane drafts, or a good one does not");
        require(own[1].skipped == 1 && own[0].skipped == 0, "a lane left out waits");
        // A sure copy needs no drafts beside it, and no trial later.
        own[1] = seasoned(0.9);
        lanes[1].copied = falling(0.99), lanes[1].copies = true;
        require(p.plan(lanes, 0).proposes && lanes[0].proposes && !lanes[1].proposes && own[1].skipped == 0, "a lane with a sure copy drafts");
    }
    { // fewer ranked positions where the deep ones promise little, and all of them again after some rounds
        DraftPolicy p = policy(1, 0.07, 1, 0.3);
        DraftHistory lane = seasoned(0.5);
        const auto shallow = falling(0.5);
        for (std::size_t d = 0; d < 3; ++d) { lane.promised[d] = shallow; }
        std::uint32_t whole = 0, short_ones = 0;
        for (int i = 0; i < 40; ++i) {
            Lane row{.history = &lane};
            const auto plan = p.plan({&row, 1}, 0);
            require(plan.proposes, "a drafter that pays is left out");
            (plan.depth == 2 ? whole : short_ones) += 1;
        }
        require(whole == 2 && short_ones == 38, "the ranked positions do not follow what they promise");
        DraftPolicy level = policy(1, 0.07, 1);
        lane.promised.back() = falling(0.95);
        Lane row{.history = &lane};
        require(level.plan({&row, 1}, 0).depth == 2, "deep drafts that promise much are not ranked");
    }
    { // what a lane's proposals promised
        const Laws laws = steady_laws(15, 0.9);
        auto tree       = std::make_unique<DraftTree>();
        DraftHistory lane;
        tree->build({.anchor = 1, .lattice = laws.view()}, lane.laws);
        lane.promise(*tree, 2);
        require(lane.proposals == 1 && near(lane.promised[2][3], tree->expected(16)) && near(lane.promised[0][3], tree->expected(16, 3)) &&
                    lane.promised[0][3] < lane.promised[1][3] && lane.promised[1][3] < lane.promised[2][3], "a proposal's promise");
        const double deep = lane.promised[2][3];
        lane.promise(*tree, 0);
        require(lane.promised[2][3] == deep, "a shallow proposal changed what the deep positions promise");
    }
}

void times() {
    // A single host stall must not strand a short request on a larger tree
    // when the extra columns buy virtually no acceptance. Sustained costs count.
    DraftPolicy single = policy(2, 0.25, 1);
    const std::array<RowTokens, 1> short_chain{falling(0.5)};
    const auto small = [&] {
        const auto choice = single.choose(short_chain, 2, 256);
        return !choice.plain && choice.shape == 0;
    };
    require(small(), "short chain started on an oversized tree");
    single.observe(DraftPolicy::tree(0), 256, 1000);
    require(small(), "one stall priced the narrow tree out of later rounds");
    for (int i = 0; i < 20; ++i) { single.observe(DraftPolicy::tree(0), 256, 20); }
    require(!small(), "repeated high costs left the narrow tree in use");

    DraftPolicy p       = policy(2, 0.1);
    const auto call     = DraftPolicy::tree(1);
    const double before = p.milliseconds(call, 100);
    p.observe(call, 100, 1000.0); // a stall
    require(near(p.milliseconds(call, 100), 3 * before), "a stalled first round is not capped");
    for (int i = 0; i < 200; ++i) { p.observe(call, 100, 12.0); }
    require(std::abs(p.milliseconds(call, 100) - 12.0) < 0.01, "a time does not follow the rounds");
    require(p.milliseconds(call, 40000) == before && p.milliseconds(DraftPolicy::tree(2), 100) != 12.0 && p.milliseconds(DraftPolicy::proposal(8, 2), 100) == 2 &&
                p.milliseconds(DraftPolicy::plain(8), 100) == 10.8, "a time leaked to another call");
    p.observe(DraftPolicy::proposal(2, 1), 200000, 2.5); // beside a lane of 200,000 tokens
    require(p.milliseconds(DraftPolicy::proposal(2, 1), 100) == 2.5 && p.milliseconds(DraftPolicy::proposal(2, 2), 100) == 2,
            "a proposal's time depends on the target's history");
    const DraftPolicy empty({2, 4}, 2);
    require(empty.milliseconds(DraftPolicy::tree(1), 0) > empty.milliseconds(DraftPolicy::plain(1), 0) && empty.milliseconds(DraftPolicy::proposal(1, 0), 0) > 0,
            "unmeasured times are not ordered");
}
// The host's part of a round of eight lanes, which the GPU waits for: printed, as it depends on the machine.
void host_time() {
    auto trees = std::make_unique<std::array<DraftTree, 8>>();
    const DraftHistory lane;
    std::vector<Laws> laws;
    for (std::uint32_t s = 0; s < 64; ++s) { laws.push_back(random_laws(15, 1.0 + s % 8, 100 + s)); }
    DraftPolicy p = policy(2, 0.1);
    double tokens = 0;
    const auto began     = std::chrono::steady_clock::now();
    constexpr int kTimes = 2000;
    for (int i = 0; i < kTimes; ++i) {
        std::array<RowTokens, 8> promised{};
        for (std::size_t r = 0; r < trees->size(); ++r) {
            (*trees)[r].build({.anchor = 1, .lattice = laws[(static_cast<std::size_t>(i) * 8 + r) % laws.size()].view()}, lane.laws);
            promised[r] = tree_rows((*trees)[r]);
        }
        tokens += p.choose(promised, 1.0, 0).plain ? 0 : 1;
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count() / kTimes;
    std::cout << "eight trees and their call: " << us << " us" << (tokens > 0 ? "" : " (nothing chosen)") << '\n';
}
} // namespace

int main() {
    try {
        best_trees();
        copied_trees();
        learning();
        copy_roles();
        calls();
        proposals();
        times();
        host_time();
        std::cout << "OK Muse draft trees and policy\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
