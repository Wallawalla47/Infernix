#pragma once

// What a round verifies, for one to eight lanes together (--draft-tokens auto, --ngram-draft-tokens): the DFlash2 drafter's
// drafts, text copied from a lane's own history, or nothing.
//
// The drafter proposes its whole block in one pass, which costs time of its own; a copy costs none. A verification call
// costs time by its columns, lanes times width, and every lane of a round has the same width. The round takes what promises
// the most tokens a second:
//   - before a proposal it compares the copies at hand, or a plain round, with a drafted round at the lanes' recent
//     expectations. Where drafting loses to a plain round it is tried again after 2 such rounds, then 4, 8 and every 16.
//     A lane with a good copy takes no part in the proposal where its drafts promise too little more to pay for it;
//   - after a proposal it chooses the width from the drafts' own probabilities, and each lane verifies its drafts or its
//     copy, whichever promises more there.
// A draft's acceptance is its probability calibrated on what the lane's rounds accepted (runtime/speculative/
// draft_length.h), a copied token's the lane's own rate for matches of that length. The times come from the calls
// themselves, measured once at startup and again by every round.
//
// Lanes of a round need not verify the same number of drafts: the call may be split into rows of kSplitColumns columns, of which a
// lane takes as many, one after another, as its drafts are worth (split()).
//
// A round of one lane may verify a tree instead of its chain (TreePolicy): the drafter's lattice, or several copies, as paths.
//
// The choice changes only the time: a lane's tokens are the target's own draws whatever is verified.

#include "runtime/speculative/draft_length.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::muse_glimmer {

// The most columns a verification call has over all its lanes: eight lanes of 16, or two of 64.
inline constexpr std::uint32_t kMaxVerifyColumns = 128;
// The most columns a lane takes of a split call.
inline constexpr std::uint32_t kMaxSplitWidth = 16;

// A lane's own record.
struct DraftHistory {
    runtime::speculative::DraftCalibration calibration;
    // [w]: the mean tokens its rounds expected of the policy's width w; empty before its first proposal.
    std::vector<double> expected;
    std::uint32_t proposals = 0;
    // A copied token's acceptance by the length of the match it continues: under 8, 12 and 16 tokens, and beyond. The
    // first values are Qwen3.8-Flash-Next's and Inkling 2's.
    std::array<double, 4> copies{0.75, 0.88, 0.93, 0.96};
    // A tree round's tokens over its main chain's alone, of drafts and of copies. The first value is Inkling 2's.
    double draft_tree_gain = 1.1, copy_tree_gain = 1.1;
    DraftHistory() noexcept { calibration.reset(); }

    [[nodiscard]] static std::size_t copy_bucket(std::uint32_t matched) noexcept {
        return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : 3;
    }
};

// Contexts below 8K, 32K and 128K tokens, and beyond: a call's time is kept for each.
inline constexpr std::size_t kContextBuckets = 4;
[[nodiscard]] constexpr std::size_t context_bucket(std::uint32_t position) noexcept {
    return position < 8192 ? 0 : position < 32768 ? 1 : position < 131072 ? 2 : 3;
}

// A call's time: a startup measurement until a round's own.
struct CallTime {
    double ms     = 0; // 0: not measured
    bool measured = false;
    void observe(double now) noexcept {
        // One stalled round may not put a width out of reach: nothing measures again what is never chosen.
        if (ms > 0) { now = std::min(now, (measured ? 1.5 : 3.0) * ms); }
        ms       = measured ? ms + 0.1 * (now - ms) : now;
        measured = true;
    }
};

class DraftPolicy {
public:
    static constexpr std::uint32_t kFirstProbe = 2, kLastProbe = 16; // plain rounds before the drafter is tried again
    static constexpr std::uint32_t kTrial      = 4; // the proposals a lane makes before its expectation may stop it
    static constexpr double kPlainGain         = 1.05; // what a round without a proposal must promise over a drafted one

    static constexpr std::uint32_t kSplitColumns = 4; // of a split call's row

    // `widths`: the columns a lane a captured call verifies, ascending from 1. `splits`: the rows a split call may have, ascending.
    DraftPolicy(std::vector<std::uint32_t> widths, std::uint32_t lanes, std::vector<std::uint32_t> splits = {})
        : widths_(std::move(widths)), splits_(std::move(splits)), lanes_(lanes) {
        split_width_ = static_cast<std::size_t>(std::ranges::find(widths_, kSplitColumns) - widths_.begin());
        if (widths_.empty() || widths_.front() != 1 || !std::ranges::is_sorted(widths_) || lanes == 0 || !std::ranges::is_sorted(splits_) ||
            (!splits_.empty() && split_width_ == widths_.size())) {
            throw std::invalid_argument("Muse Glimmer: invalid verification widths");
        }
        calls_.resize(kContextBuckets * lanes * (widths_.size() + 1));
        split_calls_.resize(kContextBuckets * splits_.size());
    }

    [[nodiscard]] std::span<const std::uint32_t> widths() const noexcept { return widths_; }
    [[nodiscard]] std::span<const std::uint32_t> splits() const noexcept { return splits_; }

    // A startup time of a batch's proposal (`width` kProposal; its batch holds only the rows that draft) or its call of widths()[width]: the estimate until a round's own.
    static constexpr std::size_t kProposal = static_cast<std::size_t>(-1);
    void seed(std::uint32_t batch, std::size_t width, double ms) noexcept {
        for (std::size_t b = 0; b < kContextBuckets; ++b) { call(b, batch, width) = {ms, false}; }
    }
    // A round's time; `position`: its longest lane's.
    void observe(std::uint32_t batch, std::size_t width, std::uint32_t position, double ms) noexcept {
        call(context_bucket(position), batch, width).observe(ms);
    }
    [[nodiscard]] double milliseconds(std::uint32_t batch, std::size_t width, std::uint32_t position) const noexcept {
        const double ms = const_cast<DraftPolicy*>(this)->call(context_bucket(position), batch, width).ms;
        if (ms > 0) { return ms; }
        // Nothing measured (no graphs): an RTX 5090's round times, 19 December 2026.
        return width == kProposal ? 2.2 + 1.15 * batch : 10.2 + 0.2 * batch * widths_[width];
    }

    // The same of a split call of splits()[split] rows. One of no more rows than there are lanes is the call of that many lanes.
    void seed_split(std::size_t split, double ms) noexcept {
        if (splits_[split] <= lanes_) { return; }
        for (std::size_t b = 0; b < kContextBuckets; ++b) { split_calls_[b * splits_.size() + split] = {ms, false}; }
    }
    void observe_split(std::size_t split, std::uint32_t position, double ms) noexcept {
        if (splits_[split] <= lanes_) { return observe(splits_[split], split_width_, position, ms); }
        split_calls_[context_bucket(position) * splits_.size() + split].observe(ms);
    }
    [[nodiscard]] double split_milliseconds(std::size_t split, std::uint32_t position) const noexcept {
        if (splits_[split] <= lanes_) { return milliseconds(splits_[split], split_width_, position); }
        const double ms = split_calls_[context_bucket(position) * splits_.size() + split].ms;
        return ms > 0 ? ms : 10.2 + 0.2 * kSplitColumns * splits_[split];
    }
    void force_split(bool on) noexcept { forced_ = on; } // tests: every round that can

    // What a lane can verify this round.
    struct Row {
        DraftHistory* history = nullptr;       // null: none of the drafter's
        std::span<const float> probabilities;  // its drafts', once proposed
        std::uint32_t most = 0;                // the drafts it may verify
        std::uint32_t copies = 0;              // the copied tokens at hand
        double copy_rate = 0;                  // the acceptance of each
        bool copied = false;                   // the choice: its copy, not its drafts
        bool proposes = false;                 // plan()'s: the drafter drafts for it
        std::uint32_t split = 0;               // split()'s: the rows it takes of the call
    };
    // The tokens the row's choice is expected to give in a round of `columns` columns.
    [[nodiscard]] double expected(const Row& row, std::uint32_t columns) const noexcept {
        return row.copied ? copy_tokens(row, columns) : draft_tokens(row, columns);
    }
    struct Plan {
        bool proposes     = false; // the drafter proposes, then choose()
        std::size_t width = 0;     // the index in widths() of a round without a proposal
    };
    // Before any proposal. Without one, the rows with a copy verify it (`copied`).
    [[nodiscard]] Plan plan(std::span<Row> rows, std::uint32_t position) {
        const auto batch = static_cast<std::uint32_t>(rows.size());
        std::vector<double>& tokens = scratch_;
        tokens.assign(widths_.size(), 0.0);
        bool drafts = false, trial = false;
        for (Row& row : rows) {
            for (std::size_t w = 0; w < widths_.size(); ++w) { tokens[w] += copy_tokens(row, widths_[w]); }
            row.copied   = row.copies != 0;
            row.proposes = row.history != nullptr;
            drafts       = drafts || row.history != nullptr;
            trial        = trial || (row.history != nullptr && row.history->proposals < kTrial);
        }
        const Best without = best(tokens, batch, position, 0.0);
        if (!drafts) { return {false, without.width}; }
        const double rate = proposers(rows, position);
        if (trial) { return {true, 0}; }
        if (rate * kPlainGain >= without.rate) {
            plain_rounds_ = 0;
            probe_        = kFirstProbe;
            return {true, 0};
        }
        // Copies end by themselves: only plain rounds wait for a probe.
        if (without.width != 0 || plain_rounds_++ < probe_) { return {false, without.width}; }
        plain_rounds_ = 0;
        probe_        = std::min(2 * probe_, kLastProbe);
        return {true, 0};
    }

    // After a proposal: the index in widths() the round verifies, and which rows take their copy.
    [[nodiscard]] std::size_t choose(std::span<Row> rows, std::uint32_t position) {
        const auto batch = static_cast<std::uint32_t>(rows.size());
        std::vector<double>& tokens = scratch_;
        tokens.assign(widths_.size(), 0.0);
        for (const Row& row : rows) {
            if (row.history != nullptr) {
                auto& mean = row.history->expected;
                mean.resize(widths_.size());
                // The mean of the first proposals, then of about the last eight.
                const double weight = std::max(kExpectedWeight, 1.0 / ++row.history->proposals);
                for (std::size_t w = 0; w < widths_.size(); ++w) { mean[w] += weight * (draft_tokens(row, widths_[w]) - mean[w]); }
            }
            for (std::size_t w = 0; w < widths_.size(); ++w) { tokens[w] += std::max(copy_tokens(row, widths_[w]), draft_tokens(row, widths_[w])); }
        }
        const std::size_t width = best(tokens, batch, position, milliseconds(proposals(rows), kProposal, position)).width;
        for (Row& row : rows) { row.copied = row.copies != 0 && copy_tokens(row, widths_[width]) > draft_tokens(row, widths_[width]); }
        return width;
    }

    // After choose() took `width`: the index in splits() of the split call that promises more tokens a second than that, if any, with
    // the rows of it each lane takes (Row::split, all at least one) and which lanes take their copy.
    [[nodiscard]] std::optional<std::size_t> split(std::span<Row> rows, std::uint32_t position, std::size_t width) {
        if (splits_.empty() || rows.size() < 2) { return std::nullopt; }
        const std::size_t batch = rows.size(), most = splits_.back();
        const double before     = milliseconds(proposals(rows), kProposal, position);
        // [r][n]: the most tokens the first r lanes expect of n rows, and how many of them lane r - 1 takes.
        constexpr std::uint32_t kMost = kMaxSplitWidth / kSplitColumns;
        std::vector<std::pair<double, std::uint32_t>> table((batch + 1) * (most + 1), {-1.0, 0});
        const auto at = [&](std::size_t r, std::size_t n) -> auto& { return table[r * (most + 1) + n]; };
        at(0, 0)      = {0.0, 0};
        double whole  = 0;
        for (std::size_t r = 0; r < batch; ++r) {
            whole += expected(rows[r], widths_[width]);
            for (std::uint32_t k = 1; k <= kMost; ++k) {
                const double tokens = std::max(copy_tokens(rows[r], k * kSplitColumns), draft_tokens(rows[r], k * kSplitColumns));
                for (std::size_t n = k; n <= most; ++n) {
                    const double now = at(r, n - k).first + tokens;
                    if (at(r, n - k).first >= 0 && now > at(r + 1, n).first) { at(r + 1, n) = {now, k}; }
                }
            }
        }
        double rate = forced_ ? 0 : whole / (before + milliseconds(static_cast<std::uint32_t>(batch), width, position));
        std::optional<std::size_t> chosen;
        std::size_t taken = 0;
        for (std::size_t s = 0; s < splits_.size(); ++s) {
            if (splits_[s] <= batch) { continue; } // a row a lane is a width of its own
            std::size_t best = batch;
            for (std::size_t n = batch; n <= splits_[s]; ++n) {
                if (at(batch, n).first > at(batch, best).first) { best = n; }
            }
            const double now = at(batch, best).first / (before + split_milliseconds(s, position));
            if (now > rate * (1 + 1e-9)) { rate = now, chosen = s, taken = best; }
        }
        if (!chosen) { return std::nullopt; }
        for (std::size_t r = batch; r != 0; --r) {
            rows[r - 1].split = at(r, taken).second;
            taken -= rows[r - 1].split;
        }
        for (Row& row : rows) {
            const std::uint32_t columns = row.split * kSplitColumns;
            row.copied                  = row.copies != 0 && copy_tokens(row, columns) > draft_tokens(row, columns);
        }
        return chosen;
    }

    // What became of a row's verified drafts, or of its verified copy of a match of copy_bucket `bucket`.
    static void learn(DraftHistory& history, std::span<const float> probabilities, std::uint32_t verified,
                      std::uint32_t accepted) noexcept {
        history.calibration.observe(probabilities, verified, accepted, kWeight);
    }
    static void learn_copy(DraftHistory& history, std::size_t bucket, std::uint32_t verified, std::uint32_t accepted) noexcept {
        double& rate = history.copies[bucket];
        for (std::uint32_t i = 0; i < verified && i <= accepted; ++i) { rate += kCopyWeight * ((i < accepted ? 1.0 : 0.0) - rate); }
    }

private:
    static constexpr double kWeight = 0.1, kExpectedWeight = 0.125, kCopyWeight = 1.0 / 16;
    struct Best {
        std::size_t width = 0;
        double rate       = 0;
    };

    [[nodiscard]] static std::uint32_t proposals(std::span<const Row> rows) noexcept {
        return std::max(1U, static_cast<std::uint32_t>(std::ranges::count_if(rows, [](const Row& row) { return row.history != nullptr; })));
    }
    // Chooses the rows the drafter drafts for (`proposes`) and returns the tokens a millisecond that promises. A row without a
    // copy, or with too few proposals to judge, always takes part; of the others those whose drafts promise most over their
    // copies at a width, as many as pay for themselves there.
    [[nodiscard]] double proposers(std::span<Row> rows, std::uint32_t position) {
        const auto batch = static_cast<std::uint32_t>(rows.size());
        std::uint32_t always = 0;
        std::vector<std::pair<double, std::size_t>> others; // the gain of a row's drafts over its copy
        const auto optional = [](const Row& row) { return row.history != nullptr && row.copies != 0 && row.history->proposals >= kTrial; };
        double rate = 0;
        std::vector<std::size_t> taken;
        for (const Row& row : rows) { always += row.history != nullptr && !optional(row) ? 1U : 0U; }
        for (std::size_t w = 0; w < widths_.size() && (w == 0 || batch * widths_[w] <= kMaxVerifyColumns); ++w) {
            double tokens = 0;
            others.clear();
            for (std::size_t r = 0; r < rows.size(); ++r) {
                const Row& row     = rows[r];
                const double copy  = copy_tokens(row, widths_[w]);
                const bool judged  = row.history != nullptr && row.history->proposals >= kTrial;
                const double draft = judged ? std::max(copy, row.history->expected[w]) : copy;
                tokens += optional(row) ? copy : draft;
                if (optional(row)) { others.emplace_back(draft - copy, r); }
            }
            std::ranges::sort(others, std::greater<>{});
            for (std::size_t k = 0; k <= others.size(); ++k) {
                if (k != 0) { tokens += others[k - 1].first; }
                const auto count = always + static_cast<std::uint32_t>(k);
                if (count == 0) { continue; }
                const double now = tokens / (milliseconds(count, kProposal, position) + milliseconds(batch, w, position));
                if (now > rate) {
                    rate = now;
                    taken.clear();
                    for (std::size_t i = 0; i < k; ++i) { taken.push_back(others[i].second); }
                }
            }
        }
        for (Row& row : rows) { row.proposes = row.history != nullptr && !optional(row); }
        for (const std::size_t r : taken) { rows[r].proposes = true; }
        return rate;
    }
    [[nodiscard]] CallTime& call(std::size_t bucket, std::uint32_t batch, std::size_t width) noexcept {
        const std::size_t at = width == kProposal ? widths_.size() : width;
        return calls_[(bucket * lanes_ + batch - 1) * (widths_.size() + 1) + at];
    }
    // The tokens a row expects of `columns` columns from its copy (1 without one) and from its proposed drafts.
    [[nodiscard]] double copy_tokens(const Row& row, std::uint32_t columns) const noexcept {
        double reach = 1, tokens = 1;
        for (std::uint32_t i = std::min(columns - 1, row.copies); i != 0; --i) { tokens += reach *= row.copy_rate; }
        return tokens;
    }
    [[nodiscard]] double draft_tokens(const Row& row, std::uint32_t columns) const noexcept {
        if (row.history == nullptr) { return 1.0; }
        return runtime::speculative::expected_draft_tokens(row.history->calibration, row.probabilities,
                                                           static_cast<std::int32_t>(std::min(columns - 1, row.most)));
    }
    [[nodiscard]] Best best(std::span<const double> tokens, std::uint32_t batch, std::uint32_t position,
                            double before) const noexcept {
        Best chosen;
        for (std::size_t w = 0; w < tokens.size(); ++w) {
            if (w != 0 && batch * widths_[w] > kMaxVerifyColumns) { break; }
            const double rate = tokens[w] / (before + milliseconds(batch, w, position));
            if (rate > chosen.rate) { chosen = {w, rate}; }
        }
        return chosen;
    }

    std::vector<std::uint32_t> widths_, splits_;
    std::size_t split_width_ = 0; // the index in widths_ of kSplitColumns
    std::uint32_t lanes_;
    bool forced_ = false;
    std::uint32_t plain_rounds_ = 0, probe_ = kFirstProbe;
    std::vector<CallTime> calls_; // [bucket][batch - 1][width, then the proposal]
    std::vector<CallTime> split_calls_; // [bucket][split]
    std::vector<double> scratch_;
};

// The trees a round of one lane may verify, each captured: `paths` paths of `width` columns. A tree is taken where its main
// chain's expected tokens, times what trees gained the lane over their main chains, promise more a second than the chain the
// round would verify, by kMargin. Now and then a round takes the other choice, so both stay measured: while the choice stays
// the same, the first such round comes kFirstProbe offers after it last changed, each later one twice as many after the last.
class TreePolicy {
public:
    struct Shape {
        std::uint32_t paths = 0, width = 0;
    };
    static constexpr double kMargin = 1.05;

    explicit TreePolicy(std::vector<Shape> shapes) : shapes_(std::move(shapes)), calls_(kContextBuckets * shapes_.size()) {}

    [[nodiscard]] std::span<const Shape> shapes() const noexcept { return shapes_; }
    [[nodiscard]] std::size_t find(std::uint32_t paths, std::uint32_t width) const {
        const auto at = std::ranges::find_if(shapes_, [&](const Shape& s) { return s.paths == paths && s.width == width; });
        if (at == shapes_.end()) { throw std::logic_error("Muse Glimmer: a tree round of no captured shape"); }
        return static_cast<std::size_t>(at - shapes_.begin());
    }
    void seed(std::size_t shape, double ms) noexcept {
        for (std::size_t b = 0; b < kContextBuckets; ++b) { calls_[b * shapes_.size() + shape] = {ms, false}; }
    }
    void observe(std::size_t shape, std::uint32_t position, double ms) noexcept {
        calls_[context_bucket(position) * shapes_.size() + shape].observe(ms);
    }
    [[nodiscard]] double milliseconds(std::size_t shape, std::uint32_t position) const noexcept {
        const double ms = calls_[context_bucket(position) * shapes_.size() + shape].ms;
        return ms > 0 ? ms : 10.4 + 0.2 * shapes_[shape].paths * shapes_[shape].width; // no graphs: DraftPolicy's estimate
    }
    // Whether a round that could verify a tree does; `better`: the estimates' choice.
    [[nodiscard]] bool take(bool copies, bool better) noexcept {
        if (forced_) { return true; }
        Probe& p = probes_[copies ? 1 : 0];
        ++p.offers;
        if (better != p.chose) { p = {p.offers, p.offers + kFirstProbe, kFirstProbe, better}; }
        if (p.offers < p.next) { return better; }
        p.gap  = std::min(2 * p.gap, kLastProbe);
        p.next = p.offers + p.gap;
        return !better;
    }
    void force(bool on) noexcept { forced_ = on; } // tests: every round that can

private:
    static constexpr std::uint64_t kFirstProbe = 32, kLastProbe = 1024;
    struct Probe {
        std::uint64_t offers = 0, next = kFirstProbe, gap = kFirstProbe;
        bool chose = false;
    };
    std::vector<Shape> shapes_;
    std::vector<CallTime> calls_; // [bucket][shape]
    std::array<Probe, 2> probes_; // of drafts, of copies
    bool forced_ = false;
};

} // namespace infernix::models::muse_glimmer
