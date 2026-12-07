// Inkling 2's cut instances of the visit chain (include/infernix/ops/inkling2_visit.h ResidualCut; --ablate, docs/ablate.md):
// the attn lane in mlp_entry (the post-attention conv's output, before it joins the residual) and the mlp lane in
// final_mix / visit_entry's tail (the post-MLP conv's output, before cand + m), against an FP64 oracle over the plain
// instance's own conv output y (read from a plain call: a boundary layer's cand is y itself, and with cand = 0 the
// tail's output is y):
//   y' = y - alpha c d,  c = sum_h d[h] y[h]
//
// Criterion (pointwise): |y' - ref| <= 2^-22 |ref| + alpha |d_h| 2^-16 sum_j |d_j y_j|: the FP32 FMA and the FP32 dot in
// the pinned order over 2304 products (its 2^-16 of the magnitude bounds the fold with room). The tail's output is
// rounded to BF16 once more (the residual add's rounding), which the BF16 criterion adds.
//
// Also: a tiny alpha (1e-30) keeps every plain bit (a cut too small to move an element); the conv ring holds the uncut
// input (the cut acts after the ring's store); a column's bits equal the same column computed alone (one column, its
// own position, with the earlier columns' ring history); --dynamic-ablation's lane mask leaves an off lane's columns
// with the plain instance's bits (signed zeros included) and an on lane's with the cut's (lane_case).

#include "infernix/ops/inkling2_visit.h"
#include "ops/common/canonical_math.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace canon = infernix::ops::canon;
namespace ik    = infernix::ops::inkling2;
namespace moe   = infernix::ops::w4a4_moe;
using infernix::test::cuda_check;

namespace {

constexpr int kH = ik::kHidden;
int g_failures   = 0;

void fail(const char* what, int t, int h) {
    if (g_failures++ < 20) { std::fprintf(stderr, "FAIL: %s (column %d, element %d)\n", what, t, h); }
}

template <class T>
T* dalloc(std::size_t n) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    return p;
}

template <class T>
void up(T* p, const std::vector<T>& v) {
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

template <class T>
std::vector<T> down(const T* p, std::size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

std::vector<std::uint16_t> random_bf16(std::size_t n, float sd, std::mt19937& gen) {
    std::normal_distribution<float> d(0.0F, sd);
    std::vector<std::uint16_t> v(n);
    for (auto& x : v) { x = canon::f32_to_bf16_rn(d(gen)); }
    return v;
}

std::vector<float> unit_direction(std::mt19937& gen) {
    std::normal_distribution<float> d(0.0F, 1.0F);
    std::vector<float> v(kH);
    double norm = 0;
    for (auto& x : v) {
        x = d(gen);
        norm += static_cast<double>(x) * x;
    }
    norm = std::sqrt(norm);
    for (auto& x : v) { x = static_cast<float>(x / norm); }
    return v;
}

// `lanes` lanes' columns (T / lanes each, consecutive, at positions 0 ..): the column map, a zero ring a lane and the
// other device operands.
struct Fixture {
    int T, lanes;
    std::int32_t *lane, *position, *first;
    std::uint16_t *conv, *o, *h, *norm, *experts, *ring, *x, *tail_out;
    float *cand, *query, *direction;
    std::vector<std::uint16_t> o_host;
    std::vector<std::uint16_t> experts_host;

    Fixture(int columns, std::mt19937& gen, int lane_count = 1) : T(columns), lanes(lane_count) {
        lane     = dalloc<std::int32_t>(T);
        position = dalloc<std::int32_t>(T);
        first    = dalloc<std::int32_t>(lanes);
        const int per_lane = T / lanes;
        std::vector<std::int32_t> lane_of(T), pos(T);
        for (int t = 0; t < T; ++t) {
            lane_of[t] = t / per_lane;
            pos[t]     = t % per_lane;
        }
        up(lane, lane_of);
        up(position, pos);
        up(first, std::vector<std::int32_t>(lanes, 0));
        conv  = dalloc<std::uint16_t>(4 * kH);
        up(conv, random_bf16(4 * kH, 0.1F, gen));
        o     = dalloc<std::uint16_t>(static_cast<std::size_t>(T) * kH);
        o_host = random_bf16(static_cast<std::size_t>(T) * kH, 1.0F, gen);
        up(o, o_host);
        h     = dalloc<std::uint16_t>(static_cast<std::size_t>(T) * kH);
        up(h, random_bf16(static_cast<std::size_t>(T) * kH, 1.0F, gen));
        norm  = dalloc<std::uint16_t>(kH);
        up(norm, std::vector<std::uint16_t>(kH, canon::f32_to_bf16_rn(1.0F)));
        experts = dalloc<std::uint16_t>(static_cast<std::size_t>(T) * moe::kTopK * kH);
        experts_host = random_bf16(static_cast<std::size_t>(T) * moe::kTopK * kH, 0.5F, gen);
        up(experts, experts_host);
        ring     = dalloc<std::uint16_t>(static_cast<std::size_t>(lanes) * ik::kRingPositions * kH);
        x        = dalloc<std::uint16_t>(static_cast<std::size_t>(T) * kH);
        tail_out = dalloc<std::uint16_t>(static_cast<std::size_t>(T) * kH);
        cand     = dalloc<float>(static_cast<std::size_t>(T) * kH);
        query    = dalloc<float>(kH);
        up(query, std::vector<float>(kH, 0.01F));
        direction = dalloc<float>(kH);
        up(direction, unit_direction(gen));
    }
    ~Fixture() {
        for (void* p : {static_cast<void*>(lane), static_cast<void*>(position), static_cast<void*>(first),
                        static_cast<void*>(conv), static_cast<void*>(o), static_cast<void*>(h), static_cast<void*>(norm),
                        static_cast<void*>(experts), static_cast<void*>(ring), static_cast<void*>(x),
                        static_cast<void*>(tail_out), static_cast<void*>(cand), static_cast<void*>(query),
                        static_cast<void*>(direction)}) {
            cudaFree(p);
        }
    }
    void clear_ring() const {
        cuda_check(cudaMemset(ring, 0, static_cast<std::size_t>(lanes) * ik::kRingPositions * kH * 2), "ring");
    }
    [[nodiscard]] std::size_t ring_elements() const { return static_cast<std::size_t>(lanes) * ik::kRingPositions * kH; }
    [[nodiscard]] ik::ColumnMap map() const { return {lane, position, first, T}; }
    [[nodiscard]] ik::Ring ring_view() const { return {ring, kH, std::int64_t{ik::kRingPositions} * kH}; }
};

ik::MlpEntryArgs mlp_args(const Fixture& f, bool boundary) {
    ik::MlpEntryArgs m;
    m.columns  = f.T;
    m.map      = f.map();
    m.o        = f.o;
    m.conv     = f.conv;
    m.ring     = f.ring_view();
    m.h        = f.h;
    m.boundary = boundary;
    m.cand     = f.cand;
    m.query    = f.query;
    m.norm     = f.norm;
    m.x        = f.x;
    return m; // rows.rows null: no expert rows
}

// y' against y - alpha (d . y) d (FP64), for one column.
void check_cut(const float* y, const std::vector<float>& d, float alpha, const float* got, bool bf16, int t) {
    double dot = 0, magnitude = 0;
    for (int h = 0; h < kH; ++h) {
        dot += static_cast<double>(d[h]) * y[h];
        magnitude += std::abs(static_cast<double>(d[h]) * y[h]);
    }
    for (int h = 0; h < kH; ++h) {
        const double ref    = y[h] - static_cast<double>(alpha) * dot * d[h];
        const double fold   = static_cast<double>(alpha) * std::abs(d[h]) * std::ldexp(magnitude, -16);
        const double bound  = std::ldexp(std::abs(ref), -22) + fold + (bf16 ? std::ldexp(std::abs(ref) + fold, -8) : 0.0);
        if (std::abs(got[h] - ref) > bound) { fail("the cut is outside the FP64 criterion", t, h); }
    }
}

void mlp_case(int T, bool boundary, std::uint32_t seed) {
    std::mt19937 gen(seed);
    Fixture f(T, gen);
    const std::vector<float> d = down(f.direction, kH);
    // The plain call at a boundary: cand is the conv's output y itself; the ring its uncut inputs.
    f.clear_ring();
    ik::mlp_entry(mlp_args(f, true), nullptr);
    cuda_check(cudaDeviceSynchronize(), "plain mlp_entry");
    const std::vector<float> y            = down(f.cand, static_cast<std::size_t>(T) * kH);
    const std::vector<std::uint16_t> ring = down(f.ring, static_cast<std::size_t>(ik::kRingPositions) * kH);
    // The plain cand at this case's boundary flag, for the tiny-alpha check.
    f.clear_ring();
    ik::mlp_entry(mlp_args(f, boundary), nullptr);
    cuda_check(cudaDeviceSynchronize(), "plain mlp_entry");
    const std::vector<float> plain = down(f.cand, static_cast<std::size_t>(T) * kH);

    for (const float alpha : {1.0F, 2.5F, 1e-30F}) {
        f.clear_ring();
        ik::MlpEntryCutArgs c;
        static_cast<ik::MlpEntryArgs&>(c) = mlp_args(f, boundary);
        c.cut                              = {f.direction, alpha};
        ik::mlp_entry(c, nullptr);
        cuda_check(cudaDeviceSynchronize(), "mlp_entry cut");
        const std::vector<float> got = down(f.cand, static_cast<std::size_t>(T) * kH);
        if (std::memcmp(down(f.ring, ring.size()).data(), ring.data(), ring.size() * 2) != 0) {
            fail("the ring does not hold the uncut input", -1, -1);
        }
        if (alpha < 1e-20F) {
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (y[i] != 0.0F && std::memcmp(&got[i], &plain[i], 4) != 0) { fail("alpha 1e-30 moved a bit", -1, static_cast<int>(i)); }
            }
            continue;
        }
        if (boundary) {
            for (int t = 0; t < T; ++t) {
                check_cut(y.data() + static_cast<std::size_t>(t) * kH, d, alpha, got.data() + static_cast<std::size_t>(t) * kH,
                          false, t);
            }
        }
    }
}

void tail_case(int T, std::uint32_t seed) {
    std::mt19937 gen(seed);
    Fixture f(T, gen);
    const std::vector<float> d = down(f.direction, kH);
    // cand = 0: the plain tail's output is the conv's BF16 output y.
    cuda_check(cudaMemset(f.cand, 0, static_cast<std::size_t>(T) * kH * 4), "cand");
    ik::FinalArgs a;
    a.columns  = T;
    a.map      = f.map();
    a.tail     = {f.experts, f.cand, f.conv, f.ring_view()};
    a.tail_out = f.tail_out;
    a.query    = f.query;
    a.norm     = f.norm;
    a.out      = f.x;
    f.clear_ring();
    ik::final_mix(a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "plain final_mix");
    const std::vector<std::uint16_t> y16  = down(f.tail_out, static_cast<std::size_t>(T) * kH);
    const std::vector<std::uint16_t> ring = down(f.ring, static_cast<std::size_t>(ik::kRingPositions) * kH);
    std::vector<float> y(y16.size());
    for (std::size_t i = 0; i < y.size(); ++i) { y[i] = canon::bf16_to_f32(y16[i]); }

    for (const float alpha : {1.0F, 2.5F, 1e-30F}) {
        f.clear_ring();
        ik::final_mix(a, ik::ResidualCut{f.direction, alpha}, nullptr);
        cuda_check(cudaDeviceSynchronize(), "final_mix cut");
        const std::vector<std::uint16_t> got16 = down(f.tail_out, y16.size());
        if (std::memcmp(down(f.ring, ring.size()).data(), ring.data(), ring.size() * 2) != 0) {
            fail("the ring does not hold the uncut input", -1, -1);
        }
        if (alpha < 1e-20F) {
            // An element the plain output holds as exactly zero takes the cut's own tiny value (the oracle below).
            for (std::size_t i = 0; i < y16.size(); ++i) {
                if (y[i] != 0.0F && got16[i] != y16[i]) { fail("alpha 1e-30 moved a bit", -1, static_cast<int>(i)); }
            }
        }
        std::vector<float> got(got16.size());
        for (std::size_t i = 0; i < got.size(); ++i) { got[i] = canon::bf16_to_f32(got16[i]); }
        for (int t = 0; t < T; ++t) {
            check_cut(y.data() + static_cast<std::size_t>(t) * kH, d, alpha, got.data() + static_cast<std::size_t>(t) * kH, true, t);
        }
    }
}

// A column's bits are its own: the column computed at T = 1 (position p, its ring history as the wide call left it for
// positions before p) equals its row of the wide call.
void column_case(std::uint32_t seed) {
    constexpr int T = 5;
    std::mt19937 gen(seed);
    Fixture wide(T, gen);
    wide.clear_ring();
    ik::MlpEntryCutArgs c;
    static_cast<ik::MlpEntryArgs&>(c) = mlp_args(wide, true);
    c.cut                              = {wide.direction, 1.0F};
    ik::mlp_entry(c, nullptr);
    cuda_check(cudaDeviceSynchronize(), "mlp_entry cut");
    const std::vector<float> all = down(wide.cand, static_cast<std::size_t>(T) * kH);
    // Column 0 of a one-column call on the same operands (position 0: no history).
    ik::MlpEntryCutArgs one = c;
    one.columns             = 1;
    one.map.columns         = 1;
    wide.clear_ring();
    ik::mlp_entry(one, nullptr);
    cuda_check(cudaDeviceSynchronize(), "mlp_entry cut, one column");
    const std::vector<float> alone = down(wide.cand, static_cast<std::size_t>(kH));
    if (std::memcmp(alone.data(), all.data(), alone.size() * 4) != 0) { fail("a column alone differs", 0, -1); }
}

// visit_entry's tail cut (EntryCutArgs, the lean kernels of calls over kNarrowColumns columns and the narrow ones): with cand = 0 its wide
// call's tail output against y - alpha (d . y) d (FP64); with a random cand, the wide call against the same columns in two narrow calls (256, then
// the rest, the ring carried over), plain and cut, layer 0 (no mix queries), one query and three: tail output, x and ring bit for bit.
void entry_wide_case(std::uint32_t seed) {
    constexpr int T = 300, kSplit = ik::kNarrowColumns;
    static_assert(kSplit < T);
    std::mt19937 gen(seed);
    Fixture f(T, gen);
    const std::vector<float> d = down(f.direction, kH);
    const std::size_t n        = static_cast<std::size_t>(T) * kH;
    auto* queries = dalloc<float>(std::size_t{3} * kH);
    std::vector<float> query_host(std::size_t{3} * kH);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    for (float& v : query_host) { v = normal(gen); }
    up(queries, query_host);
    auto* xs = dalloc<std::uint16_t>(3 * n);
    auto* zero_cand = dalloc<float>(n);
    cuda_check(cudaMemset(zero_cand, 0, n * 4), "cand");
    auto* random_cand = dalloc<float>(n);
    std::vector<float> cand_host(n);
    for (float& v : cand_host) { v = normal(gen) * 20.0F; }
    up(random_cand, cand_host);

    struct Outputs {
        std::vector<std::uint16_t> tail, x, ring;
    };
    const auto run = [&](int nq, const float* cand, const ik::ResidualCut* cut, bool whole) {
        f.clear_ring();
        cuda_check(cudaMemset(xs, 0, 3 * n * 2), "x");
        const std::vector<int> bounds = whole ? std::vector<int>{0, T} : std::vector<int>{0, kSplit, T};
        for (std::size_t piece = 0; piece + 1 < bounds.size(); ++piece) {
            const int b = bounds[piece], e = bounds[piece + 1];
            ik::EntryCutArgs c;
            c.columns  = e - b;
            c.map      = {f.lane + b, f.position + b, f.first, e - b};
            c.tail     = {f.experts + static_cast<std::size_t>(b) * moe::kTopK * kH, const_cast<float*>(cand) + static_cast<std::size_t>(b) * kH,
                          f.conv, f.ring_view()};
            c.tail_out = f.tail_out + static_cast<std::size_t>(b) * kH;
            c.queries  = nq == 0 ? nullptr : queries;
            c.nq       = nq == 3 ? 3 : 1;
            for (int i = 0; i < (nq == 3 ? 3 : 1); ++i) {
                c.norms[i] = f.norm;
                c.x[i]     = xs + (static_cast<std::size_t>(i) * T + b) * kH;
            }
            if (cut == nullptr) {
                ik::visit_entry(static_cast<const ik::EntryArgs&>(c), nullptr);
            } else {
                c.tail_cut = *cut;
                ik::visit_entry(c, nullptr);
            }
            cuda_check(cudaDeviceSynchronize(), "visit_entry");
        }
        return Outputs{down(f.tail_out, n), down(xs, 3 * n), down(f.ring, f.ring_elements())};
    };
    for (const int nq : {0, 1, 3}) {
        const Outputs y = run(nq, zero_cand, nullptr, true); // cand = 0: the tail's output is the conv's BF16 output y
        std::vector<float> y32(y.tail.size());
        for (std::size_t i = 0; i < y32.size(); ++i) { y32[i] = canon::bf16_to_f32(y.tail[i]); }
        for (const float alpha : {1.0F, 2.5F}) {
            const ik::ResidualCut cut{f.direction, alpha};
            const Outputs got = run(nq, zero_cand, &cut, true);
            if (got.ring != y.ring) { fail("a wide entry's ring does not hold the uncut input", -1, -1); }
            std::vector<float> got32(got.tail.size());
            for (std::size_t i = 0; i < got32.size(); ++i) { got32[i] = canon::bf16_to_f32(got.tail[i]); }
            for (int t = 0; t < T; ++t) {
                check_cut(y32.data() + static_cast<std::size_t>(t) * kH, d, alpha, got32.data() + static_cast<std::size_t>(t) * kH, true, t);
            }
        }
        const ik::ResidualCut cut{f.direction, 1.5F};
        for (const bool with_cut : {false, true}) {
            const Outputs wide   = run(nq, random_cand, with_cut ? &cut : nullptr, true);
            const Outputs narrow = run(nq, random_cand, with_cut ? &cut : nullptr, false);
            if (wide.tail != narrow.tail) { fail("a wide entry's tail output differs from the narrow calls'", -1, nq); }
            if (wide.x != narrow.x) { fail("a wide entry's x differs from the narrow calls'", -1, nq); }
            if (wide.ring != narrow.ring) { fail("a wide entry's ring differs from the narrow calls'", -1, nq); }
            if (with_cut && wide.tail == run(nq, random_cand, nullptr, true).tail) { fail("the cut moved nothing (dead case)", -1, nq); }
        }
    }
    for (void* p : {static_cast<void*>(queries), static_cast<void*>(xs), static_cast<void*>(zero_cand), static_cast<void*>(random_cand)}) { cudaFree(p); }
}

// --dynamic-ablation's lane mask (ResidualCut::lane_on): in a call of several lanes, a column whose lane is off equals
// the plain instance's column bit for bit (every output the kernel writes: cand and x for mlp_entry, the tail's output
// and the final norm's for final_mix; the ring in every case) and a column whose lane is on the unmasked cut's.
void lane_case(bool boundary, std::uint32_t seed, int per_lane = 3) {
    constexpr int kLanes = 4;
    const int kPerLane = per_lane, T = kLanes * kPerLane;
    std::mt19937 gen(seed);
    Fixture f(T, gen, kLanes);
    const std::vector<std::uint8_t> on_host{1, 0, 0, 1};
    std::uint8_t* on = dalloc<std::uint8_t>(kLanes);
    up(on, on_host);
    const auto lane_on = [&](int t) { return on_host[static_cast<std::size_t>(t / kPerLane)] != 0; };
    const std::size_t n = static_cast<std::size_t>(T) * kH;

    struct Outputs {
        std::vector<float> cand;
        std::vector<std::uint16_t> x, tail, ring;
    };
    const auto run_mlp = [&](const ik::ResidualCut* cut) {
        f.clear_ring();
        if (cut == nullptr) {
            ik::mlp_entry(mlp_args(f, boundary), nullptr);
        } else {
            ik::MlpEntryCutArgs c;
            static_cast<ik::MlpEntryArgs&>(c) = mlp_args(f, boundary);
            c.cut                              = *cut;
            ik::mlp_entry(c, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "mlp_entry");
        return Outputs{down(f.cand, n), down(f.x, n), {}, down(f.ring, f.ring_elements())};
    };
    ik::FinalArgs a;
    a.columns  = T;
    a.map      = f.map();
    a.tail     = {f.experts, f.cand, f.conv, f.ring_view()};
    a.tail_out = f.tail_out;
    a.query    = f.query;
    a.norm     = f.norm;
    a.out      = f.x;
    const auto run_final = [&](const ik::ResidualCut* cut) {
        f.clear_ring();
        cuda_check(cudaMemset(f.cand, 0, n * 4), "cand");
        if (cut == nullptr) {
            ik::final_mix(a, nullptr);
        } else {
            ik::final_mix(a, *cut, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "final_mix");
        return Outputs{{}, down(f.x, n), down(f.tail_out, n), down(f.ring, f.ring_elements())};
    };
    const ik::ResidualCut all{f.direction, 1.5F};
    const ik::ResidualCut masked{f.direction, 1.5F, on};
    const auto same_column = [&](const auto& got, const auto& want, int t, const char* what) {
        const std::size_t b = static_cast<std::size_t>(t) * kH;
        if (std::memcmp(got.data() + b, want.data() + b, kH * sizeof(got[0])) != 0) { fail(what, t, -1); }
    };
    for (const bool tail : {false, true}) {
        const Outputs plain = tail ? run_final(nullptr) : run_mlp(nullptr);
        const Outputs cut   = tail ? run_final(&all) : run_mlp(&all);
        const Outputs mask  = tail ? run_final(&masked) : run_mlp(&masked);
        for (int t = 0; t < T; ++t) {
            const Outputs& want = lane_on(t) ? cut : plain;
            if (tail) {
                same_column(mask.tail, want.tail, t, "a masked column's tail output differs");
            } else {
                same_column(mask.cand, want.cand, t, "a masked column's cand differs");
            }
            same_column(mask.x, want.x, t, "a masked column's normed output differs");
        }
        if (mask.ring != plain.ring) { fail("the ring does not hold the uncut input", -1, -1); }
        // The case is live: the cut moves lane 0's columns.
        bool moved = false;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kPerLane) * kH; ++i) {
            moved = moved || (tail ? cut.tail[i] != plain.tail[i] : cut.cand[i] != plain.cand[i]);
        }
        if (!moved) { fail("the cut moved nothing on an on lane (dead case)", -1, -1); }
    }
    cudaFree(on);
}

} // namespace

INFERNIX_OP_TEST(inkling2_visit_cut) {
    std::uint32_t seed = 20261124;
    for (const int T : {1, 3, 17, 256, 257, 300}) { // 257 and 300: the lean wide kernels (kNarrowColumns is 256)
        mlp_case(T, true, seed++);
        mlp_case(T, false, seed++);
        tail_case(T, seed++);
    }
    column_case(seed++);
    lane_case(true, seed++);
    lane_case(false, seed++);
    lane_case(true, seed++, 75); // 300 columns: the wide kernels' lane masks
    lane_case(false, seed++, 75);
    entry_wide_case(seed++);
    std::printf(g_failures == 0 ? "PASS\n" : "FAILED (%d)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
