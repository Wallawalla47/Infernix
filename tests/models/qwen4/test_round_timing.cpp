// Qwen4's decode round timings (src/models/qwen4/program/round_timing.h), replaying the cases of candidates RX-69
// and RX-71 on the host:
//
// 1. RoundCostFit: one-row MTP cycles alternating K = 1 and 2 drafter steps at exactly 5 + K ms, whose first cycle
//    alone is replaced. A clean first cycle fits 0.2 rounds a draft once the fit has its rounds; a first cycle that
//    held an idle gap (0.506 s or 5.006 s) is skipped, so the fit is the same from 40 cycles on (before the fix the
//    first cycle predicted itself and entered the fit: the prior stood through 80 cycles at 0.506 s and 160 at
//    5.006 s). A slow cycle below the first-cycle bound (an offloaded round) is kept, and after a fit a cycle past
//    three predicted ones is a gap.
// 2. PlainCycleProbe in ProgramImpl's order (rows_propose chooses before observe_round measures the previous round):
//    one five-row round, then 160 more with a six-row round after every Nth. With N = 8 every probe fell before a
//    six-row round and all 20 were lost; a lost probe now brings the next one earlier (three cycles in four probes).
//    Rows that change after every probe stop probing after kAttempts.

#include "models/qwen4/program/round_timing.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

using infernix::models::qwen4::PlainCycleProbe;
using infernix::models::qwen4::RoundCostFit;
using infernix::models::qwen4::rows_round_drafted;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// The fit's rounds a draft (b / a), or -1 while it is not determined (the caller's prior stands).
double cost(const RoundCostFit& fit) {
    double a = 0.0, b = 0.0;
    return fit.fit(a, b) ? b / a : -1.0;
}

// Cycles alternating K = 1, 2 at 5 + K ms after a first K = 1 cycle of `first` seconds; the cost after each count of
// cycles in `at` is written to `out`.
void replay(double first, const int (&at)[4], double (&out)[4]) {
    RoundCostFit fit;
    int next = 0;
    for (int i = 0; i < 160; ++i) {
        const double k = 1.0 + static_cast<double>(i % 2);
        fit.observe(k, i == 0 ? first : (5.0 + k) * 1e-3);
        if (next < 4 && i + 1 == at[next]) { out[next++] = cost(fit); }
    }
}

void round_cost_fit() {
    const int at[4] = {20, 40, 80, 160};
    double clean[4], short_gap[4], long_gap[4];
    replay(6e-3, at, clean);
    replay(0.506, at, short_gap);
    replay(5.006, at, long_gap);
    for (int j = 0; j < 4; ++j) {
        require(std::fabs(clean[j] - 0.2) < 1e-9,
                "a clean trace fits 0.2 rounds a draft at " + std::to_string(at[j]) + " cycles: " +
                    std::to_string(clean[j]));
    }
    // The skipped first cycle leaves 19 at 20 cycles: below the fit's 16 decayed rounds, so the prior stands there.
    require(short_gap[0] < 0.0 && long_gap[0] < 0.0, "19 cycles do not determine the fit");
    for (int j = 1; j < 4; ++j) {
        require(std::fabs(short_gap[j] - 0.2) < 1e-9,
                "a first cycle holding a 0.5 s gap is skipped: cost at " + std::to_string(at[j]) + " cycles " +
                    std::to_string(short_gap[j]));
        require(std::fabs(long_gap[j] - 0.2) < 1e-9,
                "a first cycle holding a 5 s gap is skipped: cost at " + std::to_string(at[j]) + " cycles " +
                    std::to_string(long_gap[j]));
    }
    // A slow first cycle below kFirstCycleSeconds (an offloaded round's) is a round's; one at the bound is a gap.
    {
        RoundCostFit fit;
        require(fit.observe(1.0, 0.3), "a 0.3 s first cycle is taken");
        RoundCostFit at_bound;
        require(!at_bound.observe(1.0, infernix::models::qwen4::kFirstCycleSeconds), "a first cycle at 0.5 s is a gap");
    }
    // After the fit (5 + K ms), a K = 1 cycle under three predicted ones (18 ms) is taken, one past them is a gap.
    {
        RoundCostFit fit;
        for (int i = 0; i < 40; ++i) {
            const double k = 1.0 + static_cast<double>(i % 2);
            fit.observe(k, (5.0 + k) * 1e-3);
        }
        RoundCostFit copy = fit;
        require(copy.observe(1.0, 17.9e-3), "a cycle under three predicted ones is taken");
        require(!fit.observe(1.0, 18.1e-3), "a cycle past three predicted ones is a gap");
    }
}

struct ProbeRun {
    std::uint32_t attempts = 0, measured = 0, lost = 0;
};

// rounds.cpp's order for the five-row row count: rows_propose (a probe stays plain; rounds count once a round
// drafted), then observe_round measures the previous round's cycle when this round has as many rows, else loses a
// plain one. `rows_after` gives the row count of the round after each of the 160 five-row rounds (0: none).
template <class Inserted>
ProbeRun probe_run(Inserted rows_after) {
    PlainCycleProbe probe;
    std::uint32_t measured = 0;
    std::uint64_t drafted  = 0;
    int last_rows          = 0;
    bool last_plain        = false;
    const auto round       = [&](int rows) {
        bool plain = false;
        if (rows == 5) {
            plain = drafted > 0 && probe.take(measured, 3, 8);
            if (!plain) { ++drafted; }
        }
        if (last_rows == 5 && last_plain) {
            if (rows == last_rows) {
                ++measured;
            } else {
                probe.lost();
            }
        }
        last_rows  = rows;
        last_plain = plain;
    };
    round(5);
    for (int i = 1; i <= 160; ++i) {
        round(5);
        if (const int other = rows_after(i); other != 0) { round(other); }
    }
    return ProbeRun{probe.attempts, measured, probe.lost_cycles};
}

void plain_cycle_probe() {
    for (const int n : {0, 7, 8, 9}) {
        const ProbeRun run = probe_run([n](int i) { return n != 0 && i % n == 0 ? 6 : 0; });
        std::printf("six-row round after every %d: %u probes, %u plain cycles measured, %u lost\n", n, run.attempts,
                    run.measured, run.lost);
        require(run.measured == 3, "N = " + std::to_string(n) + ": three plain cycles measured, got " +
                                       std::to_string(run.measured) + " of " + std::to_string(run.attempts) + " probes");
        require(run.attempts <= 4, "N = " + std::to_string(n) + ": at most four probes, got " + std::to_string(run.attempts));
    }
    // A six-row round after every five-row round loses every probe: the row count stops after kAttempts and keeps
    // its prior (before, it probed every eighth round for good).
    const ProbeRun lost = probe_run([](int) { return 6; });
    require(lost.measured == 0 && lost.attempts == PlainCycleProbe::kAttempts,
            "probes lost to a row change stop after kAttempts: " + std::to_string(lost.attempts));
    // A measured row count takes no probe.
    PlainCycleProbe done;
    for (int i = 0; i < 64; ++i) { require(!done.take(3, 3, 8), "a measured row count takes no probe"); }
}

// RX-345: a rows round whose shared length the output budget cut to zero MTP steps ran no proposal, so its cycle is a plain
// cycle (observe_round records it); one that ran steps, and every DFlash2 round with a positive length, is drafted.
void rows_round_drafting() {
    require(!rows_round_drafted(true, 3, 0), "MTP: a positive length cut to zero steps is a plain round");
    require(rows_round_drafted(true, 3, 3), "MTP: a round that ran its steps is drafted");
    require(rows_round_drafted(true, 3, 1), "MTP: a budget-shortened round that still ran a step is drafted");
    require(!rows_round_drafted(true, 0, 0), "MTP: a plain round (no length) is plain");
    require(rows_round_drafted(false, 3, 0), "DFlash2 proposes at the shared length whatever the MTP steps");
    require(!rows_round_drafted(false, 0, 0), "DFlash2: no length, no proposal");
}

} // namespace

int main() {
    try {
        round_cost_fit();
        plain_cycle_probe();
        rows_round_drafting();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "round timing test: %s\n", error.what());
        return 1;
    }
    std::printf("round timing test: ok\n");
    return 0;
}
