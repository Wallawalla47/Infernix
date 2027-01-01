// The CPU expert worker team of offloaded_sparse_moe (docs/maintainer/qwen3_8-flash-next-design.md
// §10.3): any worker count, job mix and ISA gives the single-thread expert_forward bits, and the
// team survives many rounds with workers spinning and parking. Host-only: needs no GPU.

#include "ops/op_family.h"
#include "ops/offloaded_sparse_moe/cpu/cpu_speed.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_moe_fixtures.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;

namespace {

int g_failures = 0;
bool g_quick   = false; // --quick: fewer workers and rounds, for sanitizer builds

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Round {
    std::vector<fixtures::Expert> experts;
    std::vector<std::vector<std::uint16_t>> x, y, ref;
    std::vector<int> ncols;
    std::vector<moe::CpuExpertJob> jobs;
};

Round make_round(std::mt19937& rng, const std::vector<fixtures::Expert>& pool, int n_jobs,
                 moe::ExpertActivation activation = moe::ExpertActivation::kA4,
                 const moe::ExpertShape& shape = moe::kFlashNextShape) {
    const bool a16 = activation == moe::ExpertActivation::kA16;
    const auto hidden = static_cast<std::size_t>(shape.hidden);
    Round r;
    for (int j = 0; j < n_jobs; ++j) {
        const int n = 1 + static_cast<int>(rng() % moe::kMaxColumns);
        r.experts.push_back(pool[rng() % pool.size()]);
        r.x.push_back(a16 ? fixtures::wide_range_activations(rng, n, shape.hidden)
                          : fixtures::random_activations(rng, n, shape.hidden));
        r.y.emplace_back(static_cast<std::size_t>(n) * hidden, 0xFFFF);
        r.ref.emplace_back(static_cast<std::size_t>(n) * hidden);
        r.ncols.push_back(n);
    }
    for (int j = 0; j < n_jobs; ++j) {
        moe::CpuExpertJob job;
        job.record = r.experts[j].record.data();
        job.scales = r.experts[j].scales;
        job.ncols  = r.ncols[j];
        const std::uint16_t* xr[moe::kMaxColumns];
        std::uint16_t* yr[moe::kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            job.x[c] = xr[c] = &r.x[j][static_cast<std::size_t>(c) * hidden];
            job.y[c] = &r.y[j][static_cast<std::size_t>(c) * hidden];
            yr[c]    = &r.ref[j][static_cast<std::size_t>(c) * hidden];
        }
        const moe::CpuIsa isa = g_quick ? moe::best_cpu_isa() : moe::CpuIsa::kScalar;
        if (a16) {
            moe::expert_forward_a16(isa, shape, job.record, job.scales, job.ncols, xr, yr);
        } else {
            moe::expert_forward(isa, job.record, job.scales, job.ncols, xr, yr);
        }
        r.jobs.push_back(job);
    }
    return r;
}

bool equal(const Round& r) {
    for (std::size_t j = 0; j < r.y.size(); ++j) {
        if (r.y[j] != r.ref[j]) { return false; }
    }
    return true;
}

void test_worker_counts() {
    std::mt19937 rng(5);
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < 4; ++i) { pool.push_back(fixtures::random_expert(rng, i == 1)); }
    const std::vector<int> counts = g_quick ? std::vector<int>{1, 3, 4} : std::vector<int>{1, 2, 3, 4, 7, 13, 40};
    for (int workers : counts) {
        moe::CpuExpertTeam team({.workers = workers, .spin_iterations = 256, .cpus = {}});
        for (int n_jobs : {1, 2, 5}) {
            Round r = make_round(rng, pool, n_jobs);
            team.run(r.jobs);
            if (!equal(r)) {
                std::fprintf(stderr, "workers %d jobs %d differ\n", workers, n_jobs);
                check(false, "team output equals expert_forward");
            }
        }
    }
}

// A16 teams (design §16.2.1): any worker count gives expert_forward_a16's bits, at Flash-Next's
// geometry and at Qwen3.5-122B-A10B's (up to I / 16 = 64 workers).
void test_worker_counts_a16(const moe::ExpertShape& shape) {
    std::mt19937 rng(6);
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < 4; ++i) { pool.push_back(fixtures::random_a16_expert(rng, shape)); }
    const int most = shape.h_blocks();
    const std::vector<int> counts = g_quick ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 3, 5, 13, most};
    for (int workers : counts) {
        moe::CpuExpertTeam team({.workers = workers, .spin_iterations = 256,
                                 .activation = moe::ExpertActivation::kA16, .shape = shape, .cpus = {}});
        for (int n_jobs : {1, 3, 6}) {
            Round r = make_round(rng, pool, n_jobs, moe::ExpertActivation::kA16, shape);
            team.run(r.jobs);
            if (!equal(r)) {
                std::fprintf(stderr, "A16 workers %d jobs %d differ\n", workers, n_jobs);
                check(false, "A16 team output equals expert_forward_a16");
            }
        }
    }
}

// A W4A4 team whose jobs may also take the exact W4A16 route (Options::a16_jobs; Qwen4Exp's MoeConfig::a16_decode,
// where NVIDIA's W4A4 banks decode on 16-bit activations): rounds of either arithmetic, alternating on one team, give
// expert_forward's and expert_forward_a16's bits; a W4A16 job on a team without the option is refused.
void test_a4_team_a16_jobs() {
    std::mt19937 rng(11);
    std::vector<fixtures::Expert> a4_pool, a16_pool;
    for (int i = 0; i < 3; ++i) {
        a4_pool.push_back(fixtures::random_expert(rng, i == 1));
        a16_pool.push_back(fixtures::random_a16_expert(rng, moe::kFlashNextShape));
    }
    const std::vector<int> counts = g_quick ? std::vector<int>{1, 4} : std::vector<int>{1, 3, 7, 13};
    for (int workers : counts) {
        moe::CpuExpertTeam team({.workers = workers, .spin_iterations = 256, .a16_jobs = true, .cpus = {}});
        int bad = 0;
        for (int round = 0; round < 8; ++round) {
            const bool a16 = round % 2 == 1;
            Round r        = a16 ? make_round(rng, a16_pool, 1 + round % 3, moe::ExpertActivation::kA16)
                                 : make_round(rng, a4_pool, 1 + round % 3);
            for (auto& job : r.jobs) { job.a16 = a16; }
            team.run(r.jobs);
            bad += equal(r) ? 0 : 1;
        }
        if (bad != 0) { std::fprintf(stderr, "a16_jobs workers %d: %d rounds differ\n", workers, bad); }
        check(bad == 0, "a W4A4 team's W4A16 and W4A4 rounds equal expert_forward_a16 and expert_forward");
    }
    moe::CpuExpertTeam plain({.workers = 2, .spin_iterations = 256, .cpus = {}});
    Round r = make_round(rng, a16_pool, 1, moe::ExpertActivation::kA16);
    r.jobs.front().a16 = true;
    bool refused = false;
    try {
        plain.run(r.jobs);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a W4A16 job on a W4A4 team without a16_jobs is refused");
}

void test_many_rounds_with_parking() {
    std::mt19937 rng(9);
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < 3; ++i) { pool.push_back(fixtures::random_expert(rng, false)); }
    moe::CpuExpertTeam team({.workers = 4, .spin_iterations = 64, .cpus = {}});
    int bad = 0;
    for (int round = 0; round < (g_quick ? 12 : 60); ++round) {
        Round r = make_round(rng, pool, 1 + round % 3);
        if (round % 10 == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); } // workers park
        team.run(r.jobs);
        bad += equal(r) ? 0 : 1;
    }
    check(bad == 0, "every round equals expert_forward, across spinning and parked workers");
}

// --bench: the team's rates on records spread over 256 slots (708 MB, beyond every cache, so each job reads DRAM as a
// decode miss does), W4A4 (shared input scales) and W4A16 jobs, rounds of kBenchJobs one- or eight-column jobs, at one
// and six workers. Experts/s and expert columns/s, as the engine's startup probe reports them.
// One thread: the A4 quantizer of an x column and SwiGLU of an h column, scalar and vector.
void bench_column_functions() {
    std::mt19937 rng(5);
    const auto x = fixtures::random_activations(rng, 1, moe::kHidden);
    const auto u = fixtures::random_activations(rng, 1, moe::kIntermediate);
    std::vector<infernix::ops::canon::A4Block> q(moe::kGateUpBlocks);
    std::vector<std::uint16_t> h(moe::kIntermediate);
    for (const moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::best_cpu_isa()}) {
        constexpr int kReps = 4000;
        auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) { moe::quantize_a4(isa, x.data(), moe::kHidden, 0.01F, q.data()); }
        const double quantize = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        start = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) { moe::swiglu_bf16_n(isa, x.data(), u.data(), moe::kIntermediate, h.data()); }
        const double swiglu = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%-12s A4 of a %d-element column %6.2f us; SwiGLU of %d elements %6.2f us\n", moe::cpu_isa_name(isa),
                    moe::kHidden, 1e6 * quantize / kReps, moe::kIntermediate, 1e6 * swiglu / kReps);
    }
    // The BF16 row outputs of one column (gate, up and down rows), scalar on every ISA.
    std::vector<std::int64_t> s(2 * moe::kIntermediate + moe::kHidden);
    for (auto& e : s) { e = static_cast<std::int64_t>(rng() % (1U << 30)) * 1024 - (std::int64_t{1} << 39); }
    std::uint32_t sink = 0;
    constexpr int kReps = 4000;
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        for (const std::int64_t e : s) { sink += infernix::ops::canon::a4_row_output(e + r, 1e-7F); }
    }
    const double rows = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("row outputs of a column (%zu) %6.2f us (%u)\n", s.size(), 1e6 * rows / kReps, sink & 1U);
}

// One thread, one column, records in DRAM (64 slots): each phase of a W4A4 and a W4A16 expert.
void bench_phases() {
    namespace canon = infernix::ops::canon;
    constexpr int kRecords = 64, kRounds = 3;
    const std::size_t stride = moe::kRecordBytes;
    const moe::CpuIsa isa = moe::best_cpu_isa();
    std::mt19937 rng(9);
    for (const bool a16 : {false, true}) {
        std::vector<fixtures::Expert> distinct;
        for (int i = 0; i < 4; ++i) { distinct.push_back(a16 ? fixtures::random_a16_expert(rng) : fixtures::random_expert(rng, false)); }
        std::vector<std::uint8_t> bank(stride * kRecords);
        for (int s = 0; s < kRecords; ++s) {
            std::memcpy(bank.data() + stride * s, distinct[static_cast<std::size_t>(s % 4)].record.data(), stride);
        }
        const auto x = a16 ? fixtures::wide_range_activations(rng, 1, moe::kHidden) : fixtures::random_activations(rng, 1, moe::kHidden);
        std::vector<canon::A4Block> xq(moe::kGateUpBlocks), hq(moe::kHBlocks);
        std::vector<moe::A16CpuBlock> xb(moe::kGateUpBlocks), hb(moe::kHBlocks);
        std::vector<std::uint8_t> xn(moe::kGateUpBlocks), hn(moe::kHBlocks);
        std::vector<std::uint16_t> hv(moe::kIntermediate), y(moe::kHidden);
        double t[4] = {};
        for (int r = 0; r < kRounds * kRecords; ++r) {
            const std::uint8_t* record = bank.data() + stride * static_cast<std::size_t>(r % kRecords);
            const moe::ExpertScales& scales = distinct[static_cast<std::size_t>(r % 4)].scales;
            std::uint16_t* yp = y.data();
            const auto t0 = std::chrono::steady_clock::now();
            std::chrono::steady_clock::time_point t1, t2, t3;
            if (a16) {
                const moe::A16CpuBlock* xp = xb.data();
                const moe::A16CpuBlock* hp = hb.data();
                const std::uint8_t* xnp    = xn.data();
                const std::uint8_t* hnp    = hn.data();
                std::uint16_t* hvp = hv.data();
                const int xe = moe::encode_a16(x.data(), moe::kHidden, xb.data(), xn.data());
                t1 = std::chrono::steady_clock::now();
                moe::gate_up_units_a16(isa, moe::kFlashNextShape, record, scales, &xp, &xnp, &xe, 1, 0, moe::kHBlocks, &hvp);
                t2 = std::chrono::steady_clock::now();
                const int he = moe::encode_a16(hv.data(), moe::kIntermediate, hb.data(), hn.data());
                t3 = std::chrono::steady_clock::now();
                moe::down_rows_a16(isa, moe::kFlashNextShape, record, scales, &hp, &hnp, &he, 1, 0, moe::kDownRowGroups, &yp);
            } else {
                const canon::A4Block* xp = xq.data();
                canon::A4Block* hp = hq.data();
                const canon::A4Block* hcp = hq.data();
                moe::quantize_a4(isa, x.data(), moe::kHidden, scales.input_gate, xq.data());
                t1 = std::chrono::steady_clock::now();
                moe::gate_up_units(isa, record, scales, &xp, &xp, 1, 0, moe::kHBlocks, &hp);
                t2 = t3 = std::chrono::steady_clock::now();
                moe::down_rows(isa, record, scales, &hcp, 1, 0, moe::kDownRowGroups, &yp);
            }
            const auto t4 = std::chrono::steady_clock::now();
            if (r < kRecords) { continue; } // the first pass warms the code, not the records
            t[0] += std::chrono::duration<double>(t1 - t0).count();
            t[1] += std::chrono::duration<double>(t2 - t1).count();
            t[2] += std::chrono::duration<double>(t3 - t2).count();
            t[3] += std::chrono::duration<double>(t4 - t3).count();
        }
        const double n = (kRounds - 1) * kRecords / 1e6;
        std::printf("%s one column, one thread (%s): x %6.2f us, gate/up %7.2f us, h %6.2f us, down %7.2f us\n",
                    a16 ? "W4A16" : "W4A4 ", moe::cpu_isa_name(isa), t[0] / n, t[1] / n, t[2] / n, t[3] / n);
    }
}

void bench_team() {
    bench_column_functions();
    bench_phases();
    constexpr int kSlots = 256, kDistinct = 16, kBenchJobs = 8;
    const std::size_t stride = moe::kRecordBytes;
    for (const moe::ExpertActivation activation : {moe::ExpertActivation::kA4, moe::ExpertActivation::kA16}) {
        const bool a16 = activation == moe::ExpertActivation::kA16;
        std::mt19937 rng(77);
        std::vector<fixtures::Expert> distinct;
        for (int i = 0; i < kDistinct; ++i) {
            distinct.push_back(a16 ? fixtures::random_a16_expert(rng) : fixtures::random_expert(rng, false));
        }
        std::vector<std::uint8_t> bank(stride * kSlots);
        for (int s = 0; s < kSlots; ++s) {
            std::memcpy(bank.data() + stride * s, distinct[static_cast<std::size_t>(s % kDistinct)].record.data(), stride);
        }
        const auto x = a16 ? fixtures::wide_range_activations(rng, moe::kMaxColumns, moe::kHidden)
                           : fixtures::random_activations(rng, moe::kMaxColumns, moe::kHidden);
        std::vector<std::uint16_t> y(static_cast<std::size_t>(kBenchJobs) * moe::kMaxColumns * moe::kHidden);
        for (const int workers : {1, 6}) {
            moe::CpuExpertTeam team({.workers = workers, .max_jobs = kBenchJobs, .activation = activation, .cpus = {}});
            for (const int columns : {1, 8}) {
                std::vector<moe::CpuExpertJob> jobs(kBenchJobs);
                int slot = 0;
                const auto fill = [&] {
                    for (int j = 0; j < kBenchJobs; ++j, slot = (slot + 1) % kSlots) {
                        auto& job  = jobs[static_cast<std::size_t>(j)];
                        job.record = bank.data() + stride * slot;
                        job.scales = distinct[static_cast<std::size_t>(slot % kDistinct)].scales;
                        job.ncols  = columns;
                        for (int c = 0; c < columns; ++c) {
                            job.x[c] = x.data() + static_cast<std::size_t>(c) * moe::kHidden;
                            job.y[c] = y.data() + (static_cast<std::size_t>(j) * moe::kMaxColumns + c) * moe::kHidden;
                        }
                    }
                };
                for (int warm = 0; warm < 4; ++warm) {
                    fill();
                    team.run(jobs);
                }
                const int rounds = workers == 1 ? 24 : 160;
                const auto start = std::chrono::steady_clock::now();
                for (int r = 0; r < rounds; ++r) {
                    fill();
                    team.run(jobs);
                }
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                const double experts = static_cast<double>(rounds) * kBenchJobs / seconds;
                std::printf("%s workers %d columns %d: %8.0f experts/s, %8.0f expert columns/s (%.1f us an expert, "
                            "%.2f GB/s of records)\n",
                            a16 ? "W4A16" : "W4A4 ", workers, columns, experts, experts * columns, 1e6 / experts,
                            experts * static_cast<double>(stride) / 1e9);
            }
        }
    }
}

// The team's run-time speed (CpuSpeed): requests timed at the reference rates read 1, a team twice as slow reads 2 once
// enough work is pooled, little work reads 1, the estimate follows a change within its horizon, and a new reference
// restarts it.
void test_speed_estimate() {
    moe::CpuSpeed speed;
    speed.set_reference(10'000.0, 40'000.0); // 100 us an expert, 25 us a column
    const std::vector<int> narrow(8, 1), wide(4, 8);
    check(std::abs(speed.predicted(narrow) - 8 * 100e-6) < 1e-12, "a one-column job costs the per-expert time");
    check(std::abs(speed.predicted(wide) - 4 * 200e-6) < 1e-12, "an eight-column job costs its columns' time");
    speed.add(narrow, 8 * 100e-6);
    check(speed.ratio() == 1.0, "under kMinimumSeconds of work the estimate stays 1");
    for (int i = 0; i < 300; ++i) { speed.add(narrow, 0.5 * speed.predicted(narrow)); } // 0.24 s: half a horizon
    check(speed.ratio() < 0.6 && speed.whole_ratio() == 1.0, "a rate is not judged by half a horizon of work");
    for (int i = 0; i < 400; ++i) { speed.add(narrow, 0.5 * speed.predicted(narrow)); }
    check(std::abs(speed.whole_ratio() - 0.5) < 0.01, "a team twice as fast as its rate reads 0.5 after a whole horizon");
    // 4,000 requests of 0.8 ms predicted: 3.2 s, more than six horizons, so what the fast ones left weighs 0.1 %.
    for (int i = 0; i < 4'000; ++i) { speed.add(i % 2 ? narrow : wide, 2.0 * speed.predicted(i % 2 ? narrow : wide)); }
    check(std::abs(speed.ratio() - 2.0) < 0.01, "a team taking twice the predicted time reads 2");
    // Back at the reference speed: after eight horizons of work the old ratio has decayed away.
    for (int i = 0; i < 5'000; ++i) { speed.add(wide, speed.predicted(wide)); }
    check(std::abs(speed.ratio() - 1.0) < 0.01, "the estimate follows the team back within a few horizons");
    speed.add({}, 1.0);
    check(std::abs(speed.ratio() - 1.0) < 0.01, "a request without jobs changes nothing");
    speed.set_reference(5'000.0, 20'000.0);
    speed.add(wide, 1e-3);
    check(speed.ratio() == 1.0, "a new reference restarts the estimate");
    for (auto mode : {moe::CpuArithmetic::Native, moe::CpuArithmetic::A16}) {
        const int one[] = {1};
        speed.set_reference(1000, 1000, mode);
        for (int i = 0; i < 600; ++i) {
            speed.add(one, 0.0005, mode == moe::CpuArithmetic::Native ? moe::CpuArithmetic::A8 : moe::CpuArithmetic::Native);
        }
        check(speed.whole_ratio() == 1 && speed.ratio() == 1, "other arithmetic cannot invalidate a decode rate");
        for (int i = 0; i < 600; ++i) { speed.add(one, 0.002, mode); }
        check(std::abs(speed.whole_ratio() - 2) < 1e-6, "same-class slowdown still detected");
    }
    moe::CpuSpeed unset;
    unset.add(wide, 1.0);
    check(unset.ratio() == 1.0, "without a reference the estimate stays 1");
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_team) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_team();
        return 0;
    }
    g_quick = argc > 1 && std::string(argv[1]) == "--quick";
    test_speed_estimate();
    test_worker_counts();
    test_worker_counts_a16(moe::kFlashNextShape);
    test_worker_counts_a16(moe::kQwen3_5_122BShape);
    test_a4_team_a16_jobs();
    test_many_rounds_with_parking();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe team checks passed\n");
    return 0;
}
