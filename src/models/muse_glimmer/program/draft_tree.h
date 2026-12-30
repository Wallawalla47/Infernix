#pragma once

// The tokens a lane verifies in a round, as a tree: each node a token that may follow its parent, the root the lane's last token.
//
// The nodes come from the drafter's lattice (its candidates' law after each candidate of the step before) and from copies of text the
// lane's last tokens also continue. They are taken best first, by the probability that the target draws the whole path to them, so
// every prefix of the nodes is itself the best tree of its size, and a call of any size takes the first ones.
//
//   - A candidate's probability is its law, corrected by what the lane's rounds drew (LawRecord).
//   - A copy's next token has its own rate, by the length of the match. Where the drafter also has an opinion, the two count as
//     independent ones: with a = rate, q = law, a q / (a q + (1 - a)(1 - q)); the other candidates share the rest.
//   - A second copy that goes on differently counts where the first is wrong.
//   - Where the drafter's block ends on a likely path, a copy may continue it (`extend`).

#include "infernix/types/basic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

namespace infernix::models::muse_glimmer {

// How often the target drew candidates of a law, against the law: kept by the law's size, since a drafter errs differently at 2 % and
// at 95 %.
class LawRecord {
public:
    [[nodiscard]] double corrected(double law) const noexcept {
        const Bin& b = bins_[bin(law)];
        return std::min(law * b.drawn / b.expected, 0.999);
    }
    void observe(double law, bool drawn) noexcept {
        Bin& b            = bins_[bin(law)];
        const double kept = 1 - law / kMemory; // of a rare draw many observations are kept, of a sure one few
        b.expected        = kept * b.expected + law;
        b.drawn           = kept * b.drawn + (drawn ? 1.0 : 0.0);
    }

private:
    static constexpr double kMemory = 12, kPrior = 2; // expected draws; at first the law's face value
    struct Bin {
        double expected = kPrior, drawn = kPrior;
    };
    static constexpr std::size_t kBins = 12;
    [[nodiscard]] static std::size_t bin(double law) noexcept {
        if (law < 0.1) { return law < 0.02 ? 0 : law < 0.05 ? 1 : 2; }
        return std::min<std::size_t>(2 + static_cast<std::size_t>(law * 10), kBins - 1);
    }
    std::array<Bin, kBins> bins_{};
};

// The drafter's proposal of one lane: `depth` steps of kCandidates candidates.
struct Lattice {
    static constexpr std::uint32_t kCandidates = 16;
    const TokenId* ids  = nullptr; // [depth][16]
    const float* law    = nullptr; // [depth][16 predecessors][16]; of the first step row 0
    std::uint32_t depth = 0;
};

// Text that continues some node: tokens[i] at depth + 1 + i.
struct TreeCopy {
    std::span<const TokenId> tokens;
    double rate         = 0; // of each token, once the ones before it are drawn
    std::uint8_t depth  = 0; // the depth of the node it continues
    std::uint8_t bucket = 0; // of the match, for its record
    bool archived       = false;
};

class DraftTree {
public:
    static constexpr std::uint32_t kMost = 128;   // nodes, the root among them
    static constexpr std::size_t kCopies = 4;
    static constexpr double kLeast       = 0.01;  // the path probability below which a node is worth no column
    static constexpr double kExtended    = 0.2;   // the least of a path a copy continues past the drafter's block
    static constexpr std::uint8_t kNoCopy = 0xFF;

    struct Node {
        TokenId token        = 0;
        float reach          = 1;       // the probability that the target draws the path to it
        float law            = -1;      // the drafter's of it after its parent; below 0: none
        std::uint8_t parent  = 0, depth = 0;
        std::int8_t rank     = -1;      // among its step's candidates
        std::uint8_t copies  = 0;       // the copies that go on from it
        std::uint8_t copy    = kNoCopy; // the copy it is the next token of
        bool side            = false;   // its path leaves the first child somewhere
    };

    struct Source {
        TokenId anchor = 0;
        TokenId stop = -1; // let the parent draw a likely end of turn
        Lattice lattice;                  // depth 0: no proposal
        std::span<const TreeCopy> copies; // of the root, best first, at most kCopies - 1
        std::uint32_t nodes = kMost;      // the most columns
        std::uint32_t depth = kMost - 1;  // the longest path
        double second       = 0.5;        // a second copy's rate where the first's token is not drawn
    };

    // `extend(tree, node)`: a copy that continues the path to a likely node at the end of the drafter's block, or one without tokens;
    // asked once at most.
    template <class Extend>
    void build(const Source& source, const LawRecord& record, Extend&& extend) {
        source_       = source;
        record_       = &record;
        count_        = 1;
        waiting_      = 0;
        copy_count_   = 0;
        nodes_[0]     = {.token = source.anchor};
        for (const TreeCopy& copy : source.copies.first(std::min(source.copies.size(), kCopies - 1))) {
            if (copy.tokens.empty()) { continue; }
            nodes_[0].copies |= static_cast<std::uint8_t>(1U << copy_count_);
            copies_[copy_count_++] = copy;
        }
        bool asked                = source.lattice.depth == 0;
        const std::uint32_t limit = std::min(source.nodes, kMost);
        open(0);
        while (count_ < limit && waiting_ != 0) {
            std::pop_heap(heap_.begin(), heap_.begin() + waiting_, less);
            const Waiting next = heap_[--waiting_];
            Family& family     = families_[next.parent];
            const auto at      = static_cast<std::uint8_t>(count_);
            const Child& child = family.children[next.child];
            const Node& parent = nodes_[next.parent];
            nodes_[at]         = {child.token, next.reach, child.law, next.parent, static_cast<std::uint8_t>(parent.depth + 1), child.rank,
                                  child.copies, child.copy, parent.side || family.taken != 0};
            ++family.taken;
            ++count_;
            offer(next.parent);
            if (!asked && nodes_[at].depth == source.lattice.depth && nodes_[at].copies == 0 && nodes_[at].reach >= kExtended) {
                asked = true;
                TreeCopy more = extend(std::as_const(*this), at);
                if (!more.tokens.empty()) {
                    more.depth = nodes_[at].depth;
                    nodes_[at].copies |= static_cast<std::uint8_t>(1U << copy_count_);
                    copies_[copy_count_++] = more;
                }
            }
            open(at);
        }
        double tokens = 0;
        for (std::uint32_t n = 0; n < kMost; ++n) {
            if (n < count_) { tokens += nodes_[n].reach; }
            tokens_[n] = static_cast<float>(tokens);
        }
    }
    void build(const Source& source, const LawRecord& record) {
        build(source, record, [](const DraftTree&, std::uint32_t) { return TreeCopy{}; });
    }

    [[nodiscard]] std::uint32_t size() const noexcept { return count_; }
    [[nodiscard]] const Node& node(std::uint32_t at) const noexcept { return nodes_[at]; }
    [[nodiscard]] std::span<const TreeCopy> copies() const noexcept { return {copies_.data(), copy_count_}; }
    // The tokens a round of the first `columns` nodes is expected to give: the target's own first one, and each node's path.
    [[nodiscard]] double expected(std::uint32_t columns) const noexcept { return tokens_[std::clamp(columns, 1U, kMost) - 1]; }
    // The same of a tree of the nodes at a depth of `most` or less.
    [[nodiscard]] double expected(std::uint32_t columns, std::uint32_t most) const noexcept {
        double tokens = 0;
        for (std::uint32_t n = 0; n < count_ && columns != 0; ++n) {
            if (nodes_[n].depth <= most) { tokens += nodes_[n].reach, --columns; }
        }
        return tokens;
    }
    // The nodes of the path to `at` at depths 0 .. its own.
    void path(std::uint32_t at, std::span<std::uint8_t> out) const noexcept {
        for (std::uint32_t d = nodes_[at].depth;; --d) {
            out[d] = static_cast<std::uint8_t>(at);
            if (d == 0) { return; }
            at = nodes_[at].parent;
        }
    }
    // For the node of a copy: nothing where it is the first copy to go on from its parent (its match's rate gave it its share),
    // else whether a better copy had the token drawn. By the parent's candidates, not the nodes: a later copy may rank ahead of a
    // better one, and the better one's node may be past the call's columns or none at all.
    [[nodiscard]] std::optional<bool> better_copy(std::uint32_t at, TokenId drawn) const noexcept {
        const Node& node     = nodes_[at];
        const Family& family = families_[node.parent];
        std::optional<bool> out;
        for (std::uint32_t c = 0; c < family.count; ++c) {
            const Child& child = family.children[c];
            if (child.copy < node.copy) { out = out.value_or(false) || child.token == drawn; }
        }
        return out;
    }

private:
    struct Child {
        TokenId token       = 0;
        float share         = 0; // the probability that the target draws it after its parent
        float law           = -1;
        std::int8_t rank    = -1;
        std::uint8_t copies = 0;
        std::uint8_t copy   = kNoCopy;
    };
    static constexpr std::size_t kChildren = Lattice::kCandidates + kCopies;
    struct Family {
        std::array<Child, kChildren> children; // [count], likeliest first from `taken` on as far as they are sorted
        std::uint32_t count = 0, taken = 0;
    };
    struct Waiting {
        float reach          = 0;
        std::uint8_t parent  = 0;
        std::uint8_t child   = 0;
    };
    static bool less(const Waiting& a, const Waiting& b) noexcept {
        return a.reach != b.reach ? a.reach < b.reach : a.parent != b.parent ? a.parent > b.parent : a.child > b.child;
    }

    // The next likeliest child of `parent` waits for its turn.
    void offer(std::uint8_t parent) noexcept {
        Family& family = families_[parent];
        if (family.taken >= family.count) { return; }
        std::uint32_t best = family.taken;
        for (std::uint32_t c = best + 1; c < family.count; ++c) {
            if (family.children[c].share > family.children[best].share) { best = c; }
        }
        std::swap(family.children[family.taken], family.children[best]);
        const float reach = nodes_[parent].reach * family.children[family.taken].share;
        if (reach < kLeast || waiting_ == heap_.size()) { return; }
        heap_[waiting_++] = {reach, parent, static_cast<std::uint8_t>(family.taken)};
        std::push_heap(heap_.begin(), heap_.begin() + waiting_, less);
    }

    void open(std::uint8_t at) noexcept {
        Family& family      = families_[at];
        family.count        = 0;
        family.taken        = 0;
        const Node& node    = nodes_[at];
        const auto depth    = node.depth;
        if (depth >= source_.depth) { return; }
        const float least   = static_cast<float>(kLeast) / node.reach;
        const Lattice& l    = source_.lattice;
        const bool ranked   = depth < l.depth && (depth == 0 || node.rank >= 0);
        const float* const law   = ranked ? l.law + (static_cast<std::size_t>(depth) * Lattice::kCandidates + (depth == 0 ? 0 : node.rank)) * Lattice::kCandidates : nullptr;
        const TokenId* const ids = ranked ? l.ids + static_cast<std::size_t>(depth) * Lattice::kCandidates : nullptr;
        std::array<float, Lattice::kCandidates> laws{};
        if (ranked) { std::copy_n(law, laws.size(), laws.begin()); }
        // The copies first: they take their share, and the candidates the rest.
        double left = 1, over = 1; // of the target's draw, and of the drafter's law
        std::uint32_t wrong = 0;   // the copies before that went on differently
        for (std::size_t s = 0; s < copy_count_; ++s) {
            const TreeCopy& copy   = copies_[s];
            const std::size_t step = static_cast<std::size_t>(depth) - copy.depth;
            if ((node.copies >> s & 1U) == 0 || step >= copy.tokens.size()) { continue; }
            const TokenId token = copy.tokens[step];
            const auto same     = std::find_if(family.children.begin(), family.children.begin() + family.count, [&](const Child& c) { return c.token == token; });
            const auto mark     = static_cast<std::uint8_t>(1U << s);
            if (same != family.children.begin() + family.count) {
                same->copies |= mark;
                continue;
            }
            Child child{.token = token, .copies = mark, .copy = static_cast<std::uint8_t>(s)};
            double share = wrong++ == 0 ? copy.rate : source_.second;
            if (ranked) {
                const auto found = std::find(ids, ids + Lattice::kCandidates, token);
                double q         = kUnranked;
                if (found != ids + Lattice::kCandidates) {
                    child.rank = static_cast<std::int8_t>(found - ids);
                    child.law  = laws[static_cast<std::size_t>(child.rank)];
                    over -= child.law;
                    q     = std::clamp(record_->corrected(child.law), 0.001, 0.999);
                    laws[static_cast<std::size_t>(child.rank)] = -1; // taken
                }
                share = share * q / (share * q + (1 - share) * (1 - q));
            }
            child.share = static_cast<float>(left * share);
            left -= child.share;
            family.children[family.count++] = child;
        }
        if (ranked && over > 0) {
            const double scale = left < 1 ? left / over : 1;
            for (std::size_t c = 0; c < laws.size(); ++c) {
                if (laws[c] <= 0) { continue; }
                const auto share = static_cast<float>(scale * record_->corrected(laws[c]));
                if (share < least) { continue; }
                family.children[family.count++] = {ids[c], share, laws[c], static_cast<std::int8_t>(c), 0, kNoCopy};
            }
        }
        // Spend no column predicting what follows a likely stop. The
        // parent still samples from its full distribution, even when a
        // caller ignores stop tokens and will ask for another round.
        for (std::uint32_t i = 0; i < family.count; ++i) {
            if (family.children[i].token == source_.stop) { family.children[i].share = 0; }
        }
        offer(at);
    }

    static constexpr double kUnranked = 0.02; // what the drafter gives a token outside its candidates

    Source source_;
    const LawRecord* record_ = nullptr;
    std::array<Node, kMost> nodes_;
    std::array<Family, kMost> families_;
    std::array<Waiting, 2 * kMost> heap_;
    std::array<TreeCopy, kCopies> copies_;
    std::array<float, kMost> tokens_{};
    std::uint32_t count_ = 1, waiting_ = 0;
    std::size_t copy_count_ = 0;
};

} // namespace infernix::models::muse_glimmer
