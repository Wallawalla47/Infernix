// What a round verifies (program/draft_policy.h): the choice against an exhaustive rate, a lane's first proposals, plain
// rounds where drafting is slower with a probe among them, copies against drafts, and costs that follow the rounds.

#include "models/muse_glimmer/program/draft_policy.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infernix::models::muse_glimmer;
using Row = DraftPolicy::Row;

void require(bool condition, const std::string& what) {
    if (!condition) { throw std::runtime_error(what); }
}

const std::vector<std::uint32_t> kWidths{1, 4, 8, 16, 32, 64};

DraftPolicy policy(double proposal, double fixed, double column) {
    DraftPolicy p(kWidths, 8);
    for (std::uint32_t b = 1; b <= 8; ++b) {
        p.seed(b, DraftPolicy::kProposal, proposal);
        for (std::size_t w = 0; w < kWidths.size(); ++w) { p.seed(b, w, fixed + column * b * kWidths[w]); }
    }
    return p;
}

std::vector<float> falling(double first, double ratio) {
    std::vector<float> out;
    for (int i = 0; i < 15; ++i, first *= ratio) { out.push_back(static_cast<float>(first)); }
    return out;
}

Row drafted(DraftHistory& history, std::span<const float> probabilities = {}) {
    return {.history = &history, .probabilities = probabilities, .most = 15};
}
Row copied(std::uint32_t count, double rate) { return {.copies = count, .copy_rate = rate}; }

std::size_t choose(DraftPolicy& p, Row row) { return p.choose({&row, 1}, 0); }
bool proposes(DraftPolicy& p, Row row) { return p.plan({&row, 1}, 0).proposes; }

void choices() {
    const auto sure = falling(0.99, 1.0), middling = falling(0.8, 0.97), poor = falling(0.2, 0.9);
    std::size_t copies_chosen = 0, drafts_chosen = 0;
    for (const double column : {0.01, 0.1, 0.5, 3.0}) {
        for (const auto* probabilities : {&sure, &middling, &poor}) {
            for (const std::uint32_t batch : {1U, 3U, 8U}) {
                for (const std::uint32_t copies : {0U, 9U, 63U}) {
                    DraftPolicy p = policy(2.0, 10.0, column);
                    std::vector<DraftHistory> lanes(batch);
                    std::vector<Row> rows;
                    for (auto& l : lanes) { rows.push_back(drafted(l, *probabilities)); }
                    rows.back().most       = 5; // one lane near its budget
                    rows.front().copies    = copies;
                    rows.front().copy_rate = 0.9;
                    const std::size_t got  = p.choose(rows, 100);
                    // The oracle: every width's rate, summed by hand from the deciles' centres.
                    std::size_t best = 0;
                    double rate      = 0;
                    bool copy        = false;
                    for (std::size_t w = 0; w < kWidths.size() && batch * kWidths[w] <= 128; ++w) {
                        double tokens = 0;
                        bool first    = false;
                        for (const auto& row : rows) {
                            double reach = 1, drafts = 1, copied = 1;
                            for (std::uint32_t k = 0; k < std::min({kWidths[w] - 1, row.most, 15U}); ++k) {
                                const int decile = std::min(9, static_cast<int>((*probabilities)[k] * 10));
                                reach *= (decile + 0.5) / 10;
                                drafts += reach;
                            }
                            for (std::uint32_t k = 1; k <= std::min(kWidths[w] - 1, row.copies); ++k) { copied += std::pow(0.9, k); }
                            if (&row == &rows.front()) { first = copied > drafts; }
                            tokens += std::max(copied, drafts);
                        }
                        const double r = tokens / (2.0 + 10.0 + column * batch * kWidths[w]);
                        if (r > rate) {
                            rate = r;
                            best = w;
                            copy = first;
                        }
                    }
                    require(got == best, "the chosen width is not the fastest");
                    require(rows.front().copied == copy, "a row does not verify the better of its copy and its drafts");
                    (copy ? copies_chosen : drafts_chosen) += 1;
                    for (std::size_t r = 1; r < rows.size(); ++r) { require(!rows[r].copied, "a row without a copy verifies one"); }
                }
            }
        }
    }
    require(copies_chosen != 0 && drafts_chosen != 0, "the cases do not cover both sources");
    DraftPolicy cheap = policy(1, 10, 0.01), dear = policy(1, 10, 3);
    DraftHistory a, b;
    require(choose(cheap, drafted(a, poor)) != 0 && choose(dear, drafted(b, poor)) == 0, "cost does not move the width");
}

void plain_rounds() {
    DraftPolicy p = policy(20, 10, 1); // drafting cannot pay for poor drafts
    const auto poor = falling(0.05, 1.0);
    DraftHistory lane;
    for (std::uint32_t i = 0; i < DraftPolicy::kTrial; ++i) {
        require(proposes(p, drafted(lane)), "a lane's first rounds must propose");
        (void)choose(p, drafted(lane, poor));
    }
    for (const std::uint32_t wait : {2U, 4U, 8U, 16U, 16U}) {
        for (std::uint32_t i = 0; i < wait; ++i) { require(!proposes(p, drafted(lane)), "a slower proposal was made"); }
        require(proposes(p, drafted(lane)), "the drafter is never tried again");
        (void)choose(p, drafted(lane, poor));
    }
    { // one poor proposal among good ones stops nothing
        DraftPolicy q = policy(3.4, 10.2, 0.12);
        DraftHistory good;
        const auto fair = falling(0.75, 0.95);
        for (int i = 0; i < 40; ++i) {
            require(proposes(q, drafted(good)), "one poor proposal stopped the drafter");
            (void)choose(q, drafted(good, i % 10 == 0 ? std::span<const float>(poor) : std::span<const float>(fair)));
        }
    }
    DraftPolicy fast = policy(0.1, 10, 0.01);
    const auto sure  = falling(0.99, 1.0);
    DraftHistory good;
    for (std::uint32_t i = 0; i < DraftPolicy::kTrial; ++i) { (void)choose(fast, drafted(good, sure)); }
    std::array<Row, 2> mixed{Row{}, drafted(good)};
    require(fast.plan(mixed, 0).proposes, "one drafting lane among two is worth a cheap proposal");
    {   // The drafter's batch holds the drafting lanes alone: their count prices the proposal, not the round's.
        DraftPolicy apart = fast;
        apart.seed(1, DraftPolicy::kProposal, 1.0);
        apart.seed(2, DraftPolicy::kProposal, 1000.0);
        require(apart.plan(mixed, 0).proposes, "a lane that cannot draft was charged for a proposal");
    }
}

void copies() {
    DraftPolicy p = policy(3.4, 10.2, 0.12);
    Row none, row = copied(63, 0.99);
    require(p.plan({&none, 1}, 0).width == 0 && !none.copied, "a round without a source is not plain");
    auto plan = p.plan({&row, 1}, 0); // no drafter
    require(!plan.proposes && kWidths[plan.width] == 64 && row.copied, "a long copy is not verified whole");
    row  = copied(63, 0.02);
    plan = p.plan({&row, 1}, 0);
    require(plan.width == 0, "a hopeless copy is verified");
    row  = copied(2, 0.96);
    plan = p.plan({&row, 1}, 0);
    require(kWidths[plan.width] == 4, "a short copy is verified in a wider call than it fills");
    // Eight lanes: no call beyond 128 columns.
    std::array<Row, 8> eight;
    eight.fill(copied(63, 0.999));
    require(kWidths[p.plan(eight, 0).width] == 16, "a call beyond the widest was chosen");
    // A lane whose drafts are fair: a sure copy needs no proposal, and no plain round passes for it.
    const auto fair = falling(0.75, 0.95);
    DraftHistory lane;
    for (std::uint32_t i = 0; i < DraftPolicy::kTrial; ++i) { (void)choose(p, drafted(lane, fair)); }
    for (int i = 0; i < 40; ++i) {
        Row both       = drafted(lane);
        both.copies    = 63;
        both.copy_rate = 0.96;
        require(!p.plan({&both, 1}, 0).proposes && both.copied, "a proposal was made beside a sure copy");
    }
    require(proposes(p, drafted(lane)), "the drafter does not resume after a copy");
    { // Beside lanes that draft, a lane with a sure copy takes no part; one whose copy is poor does.
        DraftPolicy q(kWidths, 8);
        for (std::uint32_t b = 1; b <= 8; ++b) {
            q.seed(b, DraftPolicy::kProposal, 2.2 + 1.15 * b);
            for (std::size_t w = 0; w < kWidths.size(); ++w) { q.seed(b, w, 10.2 + 0.2 * b * kWidths[w]); }
        }
        std::array<DraftHistory, 3> lanes;
        for (auto& l : lanes) {
            for (std::uint32_t i = 0; i < DraftPolicy::kTrial; ++i) { (void)choose(q, drafted(l, fair)); }
        }
        for (const double rate : {0.99, 0.3}) {
            std::array<Row, 3> rows{drafted(lanes[0]), drafted(lanes[1]), drafted(lanes[2])};
            rows[1].copies    = 63;
            rows[1].copy_rate = rate;
            require(q.plan(rows, 0).proposes && rows[0].proposes && rows[2].proposes, "a lane without a copy lost its proposal");
            require(rows[1].proposes == (rate < 0.5), "a lane with a copy drafts where that is not worth it, or not where it is");
        }
    }
    // A copy's record: one rejection after a long acceptance costs little, repeated ones end it.
    DraftHistory record;
    const std::size_t bucket = DraftHistory::copy_bucket(20);
    require(bucket == 3 && DraftHistory::copy_bucket(4) == 0 && DraftHistory::copy_bucket(15) == 2, "a match's bucket");
    DraftPolicy::learn_copy(record, bucket, 63, 63);
    const double long_run = record.copies[bucket];
    DraftPolicy::learn_copy(record, bucket, 63, 0);
    require(long_run > 0.99 && record.copies[bucket] > 0.9 && record.copies[bucket] < long_run, "a copy's rate does not follow its rounds");
    for (int i = 0; i < 60; ++i) { DraftPolicy::learn_copy(record, bucket, 63, 0); }
    require(record.copies[bucket] < 0.05 && record.copies[0] == 0.75, "a rejected copy keeps its rate, or changes another's");
}

void costs() {
    DraftPolicy p = policy(2, 10, 0.1);
    const double before = p.milliseconds(2, 1, 100);
    p.observe(2, 1, 100, 1000.0); // a stall
    require(std::abs(p.milliseconds(2, 1, 100) - 3 * before) < 1e-9, "a stalled first round is not capped");
    for (int i = 0; i < 200; ++i) { p.observe(2, 1, 100, 12.0); }
    require(std::abs(p.milliseconds(2, 1, 100) - 12.0) < 0.01, "a cost does not follow the rounds");
    require(p.milliseconds(2, 1, 40000) == before && p.milliseconds(3, 1, 100) != 12.0, "a cost leaked to another shape");
    DraftPolicy empty(kWidths, 2);
    require(empty.milliseconds(2, 3, 0) > empty.milliseconds(1, 0, 0) && empty.milliseconds(1, DraftPolicy::kProposal, 0) > 0,
            "unmeasured costs are not ordered");
}

void learning() {
    DraftHistory lane;
    const auto sure = falling(0.95, 1.0);
    for (int i = 0; i < 100; ++i) { DraftPolicy::learn(lane, sure, 3, 0); } // confident and always wrong
    DraftPolicy p = policy(1, 10, 0.5);
    require(choose(p, drafted(lane, sure)) == 0, "rejected drafts are still verified");
}
} // namespace

// split() against every assignment of a call's rows to the lanes, and its times against what the rounds took.
void splits() {
    const auto sure = falling(0.97, 1.0), middling = falling(0.8, 0.97), poor = falling(0.15, 0.9);
    const std::vector<std::uint32_t> shapes{4, 8, 16};
    std::size_t split_rounds = 0, whole_rounds = 0;
    for (const double column : {0.02, 0.1, 0.4}) {
        for (const std::uint32_t batch : {2U, 3U, 5U}) {
            for (const std::uint32_t copies : {0U, 9U}) {
                for (const std::uint32_t most : {15U, 2U}) {
                    DraftPolicy p(kWidths, 4 + batch, shapes);
                    for (std::uint32_t b = 1; b <= 4 + batch; ++b) {
                        p.seed(b, DraftPolicy::kProposal, 2.0);
                        for (std::size_t w = 0; w < kWidths.size(); ++w) { p.seed(b, w, 10 + column * b * kWidths[w]); }
                    }
                    for (std::size_t s = 0; s < shapes.size(); ++s) { p.seed_split(s, 10 + column * 4 * shapes[s]); }
                    std::vector<DraftHistory> lanes(batch);
                    std::vector<Row> rows;
                    for (std::uint32_t r = 0; r < batch; ++r) { rows.push_back(drafted(lanes[r], r == 0 ? sure : r % 2 == 1 ? poor : middling)); }
                    rows.back().most      = most; // a lane near its budget
                    rows.back().copies    = copies;
                    rows.back().copy_rate = 0.9;
                    const std::size_t width = p.choose(rows, 100);
                    const auto value        = [&](std::uint32_t r, std::uint32_t columns) {
                        Row copy = rows[r], draft = rows[r];
                        copy.copied = true, draft.copied = false;
                        return std::max(copy.copies != 0 ? p.expected(copy, columns) : 1.0, p.expected(draft, columns));
                    };
                    double whole = 0;
                    for (std::uint32_t r = 0; r < batch; ++r) { whole += value(r, kWidths[width]); }
                    whole /= 2.0 + 10 + column * batch * kWidths[width];
                    double best = whole;
                    std::uint32_t best_shape = 0;
                    for (const std::uint32_t shape : shapes) {
                        if (shape <= batch) { continue; }
                        std::vector<std::uint32_t> of(batch, 1);
                        for (;;) { // every assignment of 1 to 4 rows a lane that fits
                            std::uint32_t total = 0;
                            double tokens       = 0;
                            for (std::uint32_t r = 0; r < batch; ++r) { total += of[r], tokens += value(r, 4 * of[r]); }
                            const double rate = tokens / (2.0 + 10 + column * 4 * shape);
                            if (total <= shape && rate > best * (1 + 1e-9)) { best = rate, best_shape = shape; }
                            std::uint32_t r = 0;
                            while (r < batch && ++of[r] > 4) { of[r++] = 1; }
                            if (r == batch) { break; }
                        }
                    }
                    const auto got = p.split(rows, 100, width);
                    require((best_shape != 0) == got.has_value(), "a round was split, or not, against its rate");
                    if (!got) {
                        ++whole_rounds;
                        continue;
                    }
                    ++split_rounds;
                    double tokens       = 0;
                    std::uint32_t total = 0;
                    for (std::uint32_t r = 0; r < batch; ++r) {
                        require(rows[r].split >= 1 && rows[r].split <= 4, "a lane without a row, or with too many");
                        total += rows[r].split, tokens += p.expected(rows[r], 4 * rows[r].split);
                    }
                    require(total <= shapes[*got] && std::abs(tokens / (2.0 + 10 + column * 4 * shapes[*got]) / best - 1) < 1e-9, "a slower split was chosen");
                }
            }
        }
    }
    std::cout << split_rounds << " rounds split, " << whole_rounds << " not\n";
    require(split_rounds != 0 && whole_rounds != 0, "the cases do not cover both choices");

    DraftPolicy p(kWidths, 4, shapes);
    for (std::size_t s = 0; s < shapes.size(); ++s) { p.seed_split(s, 99); }
    p.seed(4, 1, 20);
    require(p.split_milliseconds(0, 0) == 20, "a split call of as many rows as lanes is that call");
    p.observe_split(0, 0, 18), p.observe_split(2, 0, 50);
    require(p.milliseconds(4, 1, 0) == 18 && p.split_milliseconds(2, 0) == 50 && p.split_milliseconds(2, 9000) == 99, "a split call's time");
    DraftHistory alone;
    Row one = drafted(alone, sure);
    require(!p.split({&one, 1}, 0, p.choose({&one, 1}, 0)), "a round of one lane was split");
}

int main() {
    try {
        choices();
        plain_rounds();
        copies();
        costs();
        learning();
        splits();
        std::cout << "OK Muse draft policy\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
