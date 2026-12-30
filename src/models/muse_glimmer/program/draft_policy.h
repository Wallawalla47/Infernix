#pragma once

// What a round verifies, for one to eight lanes together (--draft-tokens auto, --ngram-draft-tokens).
//
// A lane verifies a tree of drafts (draft_tree.h) from the DFlash2 drafter, from text it copies, or from both. The call has rows of four
// columns, of which a lane takes as many as its tree is worth: a lane with a sure text many, one with a hard text one. The round takes
// what promises the most tokens a second:
//
//   - before a proposal (plan) it compares the copies at hand, or a plain round, with proposals for some or all of the lanes at what
//     each lane's last proposals promised. A lane whose drafts add less than its part of the proposal costs is left out, and tried
//     again after 2 such rounds, then 4, 8 and every 16;
//   - it also chooses how many of the block's positions the drafter ranks: a head call over fewer costs less;
//   - after the proposal (choose) it takes the call and the rows of each lane from the trees themselves.
//
// The times are those of the calls themselves, measured once at startup and again by every round. The choice changes only the time: a
// lane's tokens are the target's own draws whatever is verified.

#include "models/muse_glimmer/program/draft_tree.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::muse_glimmer {

// The most columns a verification call has over all its lanes, and a lane of it.
inline constexpr std::uint32_t kMaxVerifyColumns = 128, kMaxLaneColumns = DraftTree::kMost;
// A call's row, all of one lane.
inline constexpr std::uint32_t kRowColumns = 4, kMaxLaneRows = kMaxLaneColumns / kRowColumns;
// The positions of the block the drafter may rank.
inline constexpr std::array<std::uint32_t, 3> kDraftDepths{3, 7, 15};

// The tokens a lane is expected to give by the rows it takes of a call: [k - 1] of k rows.
using RowTokens = std::array<double, kMaxLaneRows>;
[[nodiscard]] constexpr RowTokens plain_rows() noexcept {
    RowTokens out{};
    out.fill(1.0);
    return out;
}
[[nodiscard]] inline RowTokens tree_rows(const DraftTree& tree, std::uint32_t depth = kMaxLaneColumns) noexcept {
    RowTokens out{};
    if (depth >= kMaxLaneColumns) {
        for (std::uint32_t k = 0; k < kMaxLaneRows; ++k) { out[k] = tree.expected((k + 1) * kRowColumns); }
        return out;
    }
    double tokens       = 0; // tree.expected(columns, depth) of every row's columns, in one pass
    std::uint32_t taken = 0, row = 0;
    for (std::uint32_t n = 0; n < tree.size() && row < kMaxLaneRows; ++n) {
        if (tree.node(n).depth > depth) { continue; }
        tokens += tree.node(n).reach;
        if (++taken % kRowColumns == 0) { out[row++] = tokens; }
    }
    while (row < kMaxLaneRows) { out[row++] = tokens; }
    return out;
}

// A lane's own record.
struct DraftHistory {
    LawRecord laws;
    // The mean tokens its proposals' trees promised, with drafts of at most kDraftDepths[d] positions.
    std::array<RowTokens, kDraftDepths.size()> promised{};
    std::uint32_t proposals = 0;
    std::uint32_t skipped = 0, wait = 2; // the rounds since it was left out of a proposal, and after how many it is tried again
    // A copied token's acceptance by the length of the match it continues: under 8, 12 and 16 tokens, and beyond. The
    // first values are Qwen3.8-Flash-Next's and Inkling 2's.
    std::array<double, 4> copies{0.75, 0.88, 0.93, 0.96};
    double second = 0.5; // DraftTree::Source::second

    [[nodiscard]] static std::size_t copy_bucket(std::uint32_t matched) noexcept {
        return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : 3;
    }

    // A proposal's tree, whose drafter ranked kDraftDepths[depth] positions.
    void promise(const DraftTree& tree, std::size_t depth) noexcept {
        // The mean of the first proposals, then of about the last eight.
        const double weight = std::max(0.125, 1.0 / ++proposals);
        for (std::size_t d = 0; d <= depth; ++d) {
            const RowTokens now = tree_rows(tree, d == depth ? kMaxLaneColumns : kDraftDepths[d]);
            for (std::size_t k = 0; k < now.size(); ++k) { promised[d][k] += weight * (now[k] - promised[d][k]); }
        }
    }

    // What the target drew at the nodes of `path`: the child it took, if any, of each verified node's.
    // `verified`: the first nodes of the tree, those the call had; `drawn[n]`: the target's token after path node n.
    void learn(const DraftTree& tree, std::uint32_t verified, std::span<const std::uint8_t> path, std::span<const TokenId> drawn) noexcept {
        for (std::uint32_t n = 1; n < verified; ++n) {
            const auto& node = tree.node(n);
            if (node.depth > path.size() || path[node.depth - 1U] != node.parent) { continue; }
            const bool taken = node.token == drawn[node.depth - 1U];
            if (node.law > 0) { laws.observe(node.law, taken); }
            if (node.copy == DraftTree::kNoCopy) { continue; }
            // The first copy to go on from its parent has its match's rate; one that goes on differently counts where that was wrong.
            const std::optional<bool> before = tree.better_copy(n, drawn[node.depth - 1U]);
            if (!before) {
                double& rate = copies[tree.copies()[node.copy].bucket];
                rate += kCopyWeight * ((taken ? 1.0 : 0.0) - rate);
            } else if (!*before) {
                second += kCopyWeight * ((taken ? 1.0 : 0.0) - second);
            }
        }
    }

private:
    static constexpr double kCopyWeight = 1.0 / 16;
};

// Contexts below 8K, 32K and 128K tokens, and beyond: the time of a call of the target is kept for each. A proposal has one: the drafter reads the
// last kTargetWindow positions of a lane whatever its length, and a round's longest lane may be one it does not draft for.
inline constexpr std::size_t kContextBuckets = 4;
[[nodiscard]] constexpr std::size_t context_bucket(std::uint32_t position) noexcept {
    return position < 8192 ? 0 : position < 32768 ? 1 : position < 131072 ? 2 : 3;
}

// A call's time: a startup measurement until a round's own.
struct CallTime {
    double ms     = 0; // 0: not measured
    bool measured = false;
    void observe(double now) noexcept {
        // One stalled round may not put a call out of reach: nothing measures again what is never chosen.
        if (ms > 0) { now = std::min(now, (measured ? 1.5 : 3.0) * ms); }
        ms       = measured ? ms + 0.1 * (now - ms) : now;
        measured = true;
    }
};

class DraftPolicy {
public:
    static constexpr std::uint32_t kFirstWait = 2, kLastWait = 16; // rounds before a lane left out is tried again
    static constexpr std::uint32_t kTrial     = 4;    // the proposals a lane makes before its record may leave it out
    static constexpr double kPlainGain        = 1.05; // what a round without a proposal must promise over one with
    static constexpr std::uint32_t kFullDepth = 16;   // proposals of fewer positions before one of all
    static constexpr std::size_t kLanes       = 8;

    // A call: a plain round of n lanes, a proposal for n lanes at a depth (an index in kDraftDepths), or a tree call of rows()[n].
    struct Call {
        enum class Kind : std::uint8_t { Plain, Proposal, Tree } kind = Kind::Plain;
        std::size_t n     = 1;
        std::size_t depth = 0;
    };
    [[nodiscard]] static constexpr Call plain(std::size_t lanes) noexcept { return {Call::Kind::Plain, lanes, 0}; }
    [[nodiscard]] static constexpr Call proposal(std::size_t lanes, std::size_t depth) noexcept { return {Call::Kind::Proposal, lanes, depth}; }
    [[nodiscard]] static constexpr Call tree(std::size_t shape) noexcept { return {Call::Kind::Tree, shape, 0}; }

    // `rows`: the rows a captured tree call may have, ascending.
    DraftPolicy(std::vector<std::uint32_t> rows, std::uint32_t lanes) : rows_(std::move(rows)), lanes_(lanes) {
        if (lanes == 0 || lanes > kLanes || rows_.empty() || !std::ranges::is_sorted(rows_) || rows_.back() < lanes ||
            rows_.back() * kRowColumns > kMaxVerifyColumns) {
            throw std::invalid_argument("Muse Glimmer: invalid verification calls");
        }
        calls_.resize(kContextBuckets * (lanes_ * (1 + kDraftDepths.size()) + rows_.size()));
    }
    [[nodiscard]] std::span<const std::uint32_t> rows() const noexcept { return rows_; }

    // A startup time: the estimate until a round's own.
    void seed(Call call, double ms) noexcept {
        // A single-lane tree has two startup timings in the short bucket. Give
        // them the usual moving average so a single stall cannot triple its price.
        for (std::size_t b = 0; b < kContextBuckets; ++b) {
            time(b, call) = {ms, b == 0 && lanes_ == 1 && call.kind == Call::Kind::Tree && ms > 0};
        }
    }
    // A round's time; `position`: its longest lane's.
    void observe(Call call, std::uint32_t position, double ms) noexcept { time(context_bucket(position), call).observe(ms); }
    [[nodiscard]] double milliseconds(Call call, std::uint32_t position) const noexcept {
        const double ms = const_cast<DraftPolicy*>(this)->time(context_bucket(position), call).ms;
        if (ms > 0) { return ms; }
        // Nothing measured (no graphs): about an RTX 5090's round times, 21 December 2026.
        switch (call.kind) {
        case Call::Kind::Plain: return 10.2 + 0.1 * static_cast<double>(call.n);
        case Call::Kind::Proposal: return 1.9 + static_cast<double>(call.n) * (0.8 + 0.02 * kDraftDepths[call.depth]);
        case Call::Kind::Tree: return 10.2 + 0.07 * kRowColumns * rows_[call.n];
        }
        return 0;
    }

    // A lane before a proposal.
    struct Lane {
        DraftHistory* history = nullptr;    // null: the drafter drafts nothing for it
        RowTokens copied      = plain_rows(); // what its copies promise without the drafter
        bool copies           = false;      // it has some
        bool proposes         = false;      // plan()'s: the drafter drafts for it
    };
    struct Plan {
        bool proposes     = false;
        std::size_t depth = kDraftDepths.size() - 1;
    };
    [[nodiscard]] Plan plan(std::span<Lane> lanes, std::uint32_t position) {
        const std::size_t batch = lanes.size();
        std::array<std::size_t, kLanes> order{}; // the lanes that may draft: those that must, then by what their drafts add
        std::array<double, kLanes> gain{};
        std::size_t may = 0, must = 0;
        bool due = false;
        for (const Lane& lane : lanes) { due = due || (lane.history != nullptr && lane.history->proposals >= kTrial && waited(lane, 1)); }
        for (std::size_t r = 0; r < batch; ++r) {
            lanes[r].proposes = false;
            if (lanes[r].history == nullptr) { continue; }
            const DraftHistory& history = *lanes[r].history;
            // One lane's trial takes those along that are half way to theirs: the first lane of a proposal costs the most.
            const bool wanted = history.proposals < kTrial || (due && waited(lanes[r], 2));
            must += wanted ? 1 : 0;
            gain[r]      = wanted ? 1e9 : history.promised.back()[kJudged] - lanes[r].copied[kJudged];
            order[may++] = r;
        }
        std::sort(order.begin(), order.begin() + may, [&](std::size_t a, std::size_t b) { return gain[a] != gain[b] ? gain[a] > gain[b] : a < b; });

        std::array<const RowTokens*, kLanes> promised{};
        for (std::size_t r = 0; r < batch; ++r) { promised[r] = &lanes[r].copied; }
        const std::size_t full = kDraftDepths.size() - 1;
        double best            = best_call(std::span(promised).first(batch), 0, position).rate * (must == 0 ? kPlainGain : 0);
        std::size_t taken = 0;
        for (std::size_t n = 1; n <= may; ++n) {
            Lane& lane = lanes[order[n - 1]];
            if (lane.history->proposals != 0 && lane.history->promised.back()[kJudged] > lane.copied[kJudged]) { promised[order[n - 1]] = &lane.history->promised.back(); }
            if (n < must) { continue; }
            const double rate = best_call(std::span(promised).first(batch), milliseconds(proposal(n, full), position), position).rate;
            if (rate > best || n == must) { best = rate, taken = n; }
        }
        for (std::size_t n = 0; n < may; ++n) {
            Lane& lane            = lanes[order[n]];
            DraftHistory& history = *lane.history;
            lane.proposes         = n < taken;
            if (!lane.proposes) {
                history.skipped += lane.copies ? 0 : 1; // copies end by themselves: they need no trial
                continue;
            }
            const bool trial = n < must && history.proposals >= kTrial;
            history.wait     = trial ? std::min(2 * history.wait, kLastWait) : kFirstWait;
            history.skipped  = 0;
        }
        if (taken == 0) { return {}; }
        // Fewer ranked positions: judged by what the same trees held of them.
        Plan out{true, full};
        bool judged = true;
        for (std::size_t n = 0; n < taken; ++n) { judged = judged && lanes[order[n]].history->proposals >= kTrial; }
        if (!judged || ++shallow_ > kFullDepth) {
            shallow_ = 0;
            return out;
        }
        for (std::size_t d = 0; d < full; ++d) {
            for (std::size_t r = 0; r < batch; ++r) { promised[r] = &lanes[r].copied; }
            for (std::size_t n = 0; n < taken; ++n) {
                const Lane& lane = lanes[order[n]];
                if (lane.history->promised[d][kJudged] > lane.copied[kJudged]) { promised[order[n]] = &lane.history->promised[d]; }
            }
            const double rate = best_call(std::span(promised).first(batch), milliseconds(proposal(taken, d), position), position).rate;
            if (rate > best) { best = rate, out.depth = d; }
        }
        if (out.depth == full) { shallow_ = 0; }
        return out;
    }

    // What the round verifies: a tree call and each lane's rows of it, or a plain round.
    struct Choice {
        bool plain        = true;
        std::size_t shape = 0; // of rows()
        std::array<std::uint32_t, kLanes> rows{};
    };
    // `lanes`: the tokens each promises; `before`: the time the round has spent.
    [[nodiscard]] Choice choose(std::span<const RowTokens> lanes, double before, std::uint32_t position) const {
        std::array<const RowTokens*, kLanes> promised{};
        for (std::size_t r = 0; r < lanes.size(); ++r) { promised[r] = &lanes[r]; }
        return best_call(std::span(promised).first(lanes.size()), before, position).choice;
    }
    void force(std::uint32_t rows) noexcept { forced_ = rows; } // tests: every round a tree call of at least so many rows; 0: none

private:
    static constexpr std::size_t kJudged = 3; // a lane's drafts are ranked by what 16 columns promise

    struct Best {
        Choice choice;
        double rate = 0; // tokens a millisecond
    };
    // Every lane takes a row, then the rows that promise most. A lane's rows promise less one after another, so the greedy split is the
    // best one of every call.
    [[nodiscard]] Best best_call(std::span<const RowTokens* const> lanes, double before, std::uint32_t position) const noexcept {
        const std::size_t batch = lanes.size();
        Best best;
        best.rate = forced_ != 0 ? 0 : static_cast<double>(batch) / (before + milliseconds(plain(batch), position));
        std::array<std::uint32_t, kLanes> rows{};
        double tokens = 0;
        for (std::size_t r = 0; r < batch; ++r) { rows[r] = 1, tokens += (*lanes[r])[0]; }
        std::size_t taken = batch;
        for (std::size_t s = 0; s < rows_.size(); ++s) {
            if (rows_[s] < batch) { continue; }
            for (; taken < rows_[s]; ++taken) {
                std::size_t next = batch;
                double most      = 0;
                for (std::size_t r = 0; r < batch; ++r) {
                    if (rows[r] == kMaxLaneRows) { continue; }
                    const double more = (*lanes[r])[rows[r]] - (*lanes[r])[rows[r] - 1];
                    if (more > most) { most = more, next = r; }
                }
                if (next == batch) { break; } // nothing left to verify
                ++rows[next], tokens += most;
            }
            if (rows_[s] < std::min(forced_, rows_.back())) { continue; }
            const double rate = tokens / (before + milliseconds(tree(s), position));
            if (rate > best.rate) { best = {{false, s, rows}, rate}; }
        }
        return best;
    }
    [[nodiscard]] static bool waited(const Lane& lane, std::uint32_t part) noexcept {
        return !lane.copies && lane.history->skipped != 0 && part * lane.history->skipped >= lane.history->wait;
    }
    [[nodiscard]] CallTime& time(std::size_t bucket, Call call) noexcept {
        if (call.kind == Call::Kind::Proposal) { bucket = 0; }
        const std::size_t stride = calls_.size() / kContextBuckets;
        const std::size_t at     = call.kind == Call::Kind::Plain      ? call.n - 1
                                   : call.kind == Call::Kind::Proposal ? lanes_ * (1 + call.depth) + call.n - 1
                                                                       : lanes_ * (1 + kDraftDepths.size()) + call.n;
        return calls_[bucket * stride + at];
    }

    std::vector<std::uint32_t> rows_;
    std::uint32_t lanes_, forced_ = 0;
    std::uint32_t shallow_ = 0; // proposals since one of every position
    std::vector<CallTime> calls_; // [bucket][plain by lanes, proposals by depth and lanes, tree calls]
};

} // namespace infernix::models::muse_glimmer
