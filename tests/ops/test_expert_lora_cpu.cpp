// The low-rank expert terms on the CPU expert engine (ops/expert_lora/cpu_expert_lora.h and CpuExpertJob::lora). Host-only.
//
// The arithmetic: both forms, scalar and AVX2, give the bits of the reference sequence (expert_lora_math.h) at every family's expert shape. The worker team: an
// adapted column of a W4A4 or a W4A16 job has the output of the contract written out here from the exact row sums (g' = bf16(g + term), u' likewise, h = act, the
// down rows on h, then their term), on every ISA and worker count, beside columns and jobs the adapter leaves alone, which keep expert_forward's bits. Where the
// first ranks are an always-on adapter's, a column left out has the output of those ranks alone. The same contract for GGUF, block-FP8 and MXFP4 banks, whose unadapted rows come from
// each format's own exact scalar oracle (ggml_expert_records.h, mxfp4_expert_fixtures.h).

#include "ops/common/canonical_math.h"
#include "ops/expert_lora/cpu_expert_lora.h"
#include "ops/expert_lora/expert_lora_math.h"
#include "ops/ggml_expert_records.h"
#include "ops/mxfp4_expert_fixtures.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/op_family.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace el       = infernix::ops::expert_lora;
namespace moe      = infernix::ops::offloaded_moe;
namespace canon    = infernix::ops::canon;
namespace fixtures = infernix::test::offloaded_moe;
namespace mxfp4    = infernix::test::mxfp4_fixtures;
namespace records  = infernix::test::ggml_expert;
using infernix::QType;
using infernix::ops::ExpertLoraFactors;
using Halves = std::vector<std::uint16_t>;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

Halves random_halves(std::mt19937& rng, std::size_t n, float size) {
    std::normal_distribution<float> normal(0.0F, size);
    Halves out(n);
    for (auto& v : out) { v = canon::f32_to_bf16_rn(normal(rng)); }
    return out;
}

constexpr int kExperts = 6;

struct Factors {
    Halves in_a, gate_b, up_b, down_a, down_b;
    ExpertLoraFactors f;
    int hidden, inter;

    Factors(std::mt19937& rng, int h, int i, int gate, int up, int down, bool gated, bool shared) : hidden(h), inter(i) {
        const std::size_t many = kExperts, one = shared ? 1 : kExperts;
        f.in_rank = gate + up;
        in_a      = random_halves(rng, one * static_cast<std::size_t>(f.in_rank) * h, 0.02F);
        gate_b    = random_halves(rng, many * static_cast<std::size_t>(gate) * i, 0.02F);
        up_b      = random_halves(rng, many * static_cast<std::size_t>(up) * i, 0.02F);
        down_a    = random_halves(rng, many * static_cast<std::size_t>(down) * i, 0.02F);
        down_b    = random_halves(rng, one * static_cast<std::size_t>(down) * h, 0.02F);
        f.gate_rows = gated;
        if (f.in_rank > 0) {
            f.in_a = in_a.data(), f.in_a_shared = shared;
            if (gate > 0) { f.gate = {gate_b.data(), 0, gate, false}; }
            if (up > 0) { f.up = {up_b.data(), gate, up, false}; }
        }
        if (down > 0) { f.down_a = down_a.data(), f.down_b = down_b.data(), f.down_rank = down, f.down_b_shared = shared; }
    }
    // The factors with rows of A past the always-on ranks zero: what a column left out takes.
    [[nodiscard]] Factors always_on() const {
        Factors out(*this);
        const auto cut = [](Halves& a, int ranks, int first, int rank, int kept, int in) {
            for (std::size_t e = 0; ranks > 0 && e < a.size() / (static_cast<std::size_t>(ranks) * in); ++e) {
                const auto at = a.begin() + static_cast<std::ptrdiff_t>((e * ranks + first) * in);
                std::fill(at + static_cast<std::ptrdiff_t>(kept) * in, at + static_cast<std::ptrdiff_t>(rank) * in, std::uint16_t{0});
            }
        };
        cut(out.in_a, f.in_rank, f.gate.first, f.gate.rank, f.gate.always, hidden), cut(out.in_a, f.in_rank, f.up.first, f.up.rank, f.up.always, hidden);
        cut(out.down_a, f.down_rank, 0, f.down_rank, f.down_always, inter);
        out.f.in_a = out.in_a.data(), out.f.down_a = f.down_a != nullptr ? out.down_a.data() : nullptr; // B stays this one's
        return out;
    }
    // The reference: a row range's FP32 chains, from expert_lora_math.h's own functions.
    [[nodiscard]] std::vector<float> chains(const std::uint16_t* a, bool a_shared, int a_ranks, int first, const std::uint16_t* b, bool b_shared, int rank, int in, int out,
                                            int expert, const std::uint16_t* v) const {
        std::vector<float> u(static_cast<std::size_t>(rank)), c(static_cast<std::size_t>(out));
        for (int j = 0; j < rank; ++j) { u[static_cast<std::size_t>(j)] = el::row_product(a + (static_cast<std::size_t>(a_shared ? 0 : expert) * a_ranks + first + j) * in, v, in); }
        for (int i = 0; i < out; ++i) { c[static_cast<std::size_t>(i)] = el::expand(b + static_cast<std::size_t>(b_shared ? 0 : expert) * rank * out + i, out, u.data(), rank); }
        return c;
    }
    [[nodiscard]] Halves terms(int expert, const std::uint16_t* x) const { // [gate rows, up rows] or [up rows]
        Halves out;
        const auto part = [&](const ExpertLoraFactors::Rows& r) {
            if (r.b == nullptr) {
                out.insert(out.end(), static_cast<std::size_t>(inter), std::uint16_t{0});
                return;
            }
            for (const float c : chains(f.in_a, f.in_a_shared, f.in_rank, r.first, r.b, r.shared, r.rank, hidden, inter, expert, x)) { out.push_back(canon::f32_to_bf16_rn(c)); }
        };
        if (f.gate_rows) { part(f.gate); }
        part(f.up);
        return out;
    }
    void add_down(int expert, const std::uint16_t* h, std::uint16_t* y) const {
        const auto c = chains(f.down_a, f.down_a_shared, f.down_rank, 0, f.down_b, f.down_b_shared, f.down_rank, inter, hidden, expert, h);
        for (int i = 0; i < hidden; ++i) {
            if (c[static_cast<std::size_t>(i)] != 0.0F) { y[i] = canon::f32_to_bf16_rn(canon::bf16_to_f32(y[i]) + c[static_cast<std::size_t>(i)]); }
        }
    }
};

void test_arithmetic(const char* name, int hidden, int inter, int gate, int up, int down, bool gated, bool shared, bool always = false) {
    std::mt19937 rng(static_cast<unsigned>(hidden + inter + gate));
    Factors of(rng, hidden, inter, gate, up, down, gated, shared);
    if (always) { of.f.gate.always = gate / 2, of.f.up.always = (up + 1) / 2, of.f.down_always = (down + 1) / 2; }
    const Factors t = always ? of.always_on() : of; // the reference; the calls take `of`
    const Halves x = random_halves(rng, static_cast<std::size_t>(hidden), 1.0F), h = random_halves(rng, static_cast<std::size_t>(inter), 1.0F);
    Halves y = random_halves(rng, static_cast<std::size_t>(hidden), 0.5F);
    y[3]     = 0x8000U;
    for (const bool vector : {false, true}) {
        if (vector && moe::best_cpu_isa() == moe::CpuIsa::kScalar) { continue; }
        int wrong = 0;
        for (int e = 0; e < kExperts; e += kExperts - 1) {
            if (t.f.gate_up()) {
                Halves got(static_cast<std::size_t>(inter) * (gated ? 2 : 1), 0x7FC0);
                el::cpu_gate_up_terms(vector, of.f, e, x.data(), hidden, inter, got.data(), always);
                wrong += got != t.terms(e, x.data());
                Halves out(got.size()), want(got.size());
                const Halves values = random_halves(rng, got.size(), 0.5F);
                got[1]              = 0;
                el::cpu_adapt(vector, values.data(), got.data(), static_cast<int>(got.size()), out.data());
                for (std::size_t i = 0; i < got.size(); ++i) { want[i] = el::adapted(values[i], got[i]); }
                wrong += out != want;
            }
            if (t.f.down()) {
                Halves got = y, want = y;
                el::cpu_add_down(vector, of.f, e, h.data(), hidden, inter, got.data(), always);
                t.add_down(e, h.data(), want.data());
                wrong += got != want;
                const Halves none(static_cast<std::size_t>(inter), 0); // h = 0 leaves every bit, a negative zero's too
                got = y;
                el::cpu_add_down(vector, of.f, e, none.data(), hidden, inter, got.data(), always);
                wrong += got != y;
            }
        }
        check(wrong == 0, std::string(name) + (always ? ", always-on ranks" : "") + (vector ? ", AVX2: " : ", scalar: ") + std::to_string(wrong) + " results differ from the reference");
    }
}

// One adapted column by the contract, from the exact row sums of a scalar walk.
Halves adapted_output(const moe::ExpertShape& shape, const fixtures::Expert& expert, bool a4, const Factors& t, int id, const std::uint16_t* x) {
    constexpr auto kIsa      = moe::CpuIsa::kScalar;
    const moe::Rg16Record record{expert.record.data(), nullptr};
    const int rows           = 2 * shape.intermediate;
    std::vector<std::int64_t> s(static_cast<std::size_t>(rows)), s_up;
    Halves g(static_cast<std::size_t>(shape.intermediate)), u(g.size()), h(g.size()), y(static_cast<std::size_t>(shape.hidden));
    const auto& scales = expert.scales;
    if (a4) {
        std::vector<canon::A4Block> blocks(static_cast<std::size_t>(shape.gate_up_blocks()));
        const canon::A4Block* acts[1] = {blocks.data()};
        moe::quantize_a4(kIsa, x, shape.hidden, scales.input_gate, blocks.data());
        moe::rg16_row_sums(kIsa, moe::gate_up_matrix(record, shape), 0, shape.gate_up_row_groups(), acts, 1, s.data());
        moe::quantize_a4(kIsa, x, shape.hidden, scales.input_up, blocks.data());
        s_up.resize(s.size());
        moe::rg16_row_sums(kIsa, moe::gate_up_matrix(record, shape), 0, shape.gate_up_row_groups(), acts, 1, s_up.data());
    } else {
        std::vector<moe::A16CpuBlock> blocks(static_cast<std::size_t>(shape.gate_up_blocks()));
        std::vector<std::uint8_t> narrow(blocks.size());
        const int e                      = moe::encode_a16(x, shape.hidden, blocks.data(), narrow.data());
        const moe::A16CpuBlock* acts[1]  = {blocks.data()};
        const std::uint8_t* flags[1]     = {narrow.data()};
        moe::rg16_row_sums_a16(kIsa, moe::gate_up_matrix(record, shape), 0, shape.gate_up_row_groups(), acts, flags, 1, s.data());
        for (int i = 0; i < shape.intermediate; ++i) {
            // Unit i / 16 is rows 32 (i / 16) ..: the gate at even rows, up at odd ones.
            const std::size_t at = static_cast<std::size_t>(32 * (i / 16) + 2 * (i % 16));
            g[static_cast<std::size_t>(i)] = canon::a16_row_output(s[at], e, scales.alpha_gate);
            u[static_cast<std::size_t>(i)] = canon::a16_row_output(s[at + 1], e, scales.alpha_up);
        }
    }
    if (a4) {
        for (int i = 0; i < shape.intermediate; ++i) {
            const std::size_t at = static_cast<std::size_t>(32 * (i / 16) + 2 * (i % 16));
            g[static_cast<std::size_t>(i)] = canon::a4_row_output(s[at], scales.alpha_gate);
            u[static_cast<std::size_t>(i)] = canon::a4_row_output(s_up[at + 1], scales.alpha_up);
        }
    }
    const Halves terms = t.f.gate_up() ? t.terms(id, x) : Halves(static_cast<std::size_t>(rows), 0);
    const auto plus    = [](std::uint16_t v, std::uint16_t term) {
        return (term & 0x7FFFU) == 0 ? v : canon::f32_to_bf16_rn(canon::bf16_to_f32(v) + canon::bf16_to_f32(term));
    };
    for (std::size_t i = 0; i < h.size(); ++i) { h[i] = canon::swiglu_bf16(plus(g[i], terms[i]), plus(u[i], terms[h.size() + i])); }
    std::uint16_t* out[1] = {y.data()};
    if (a4) {
        std::vector<canon::A4Block> blocks(static_cast<std::size_t>(shape.h_blocks()));
        moe::quantize_a4(kIsa, h.data(), shape.intermediate, scales.input_down, blocks.data());
        const canon::A4Block* acts[1] = {blocks.data()};
        moe::down_rows(kIsa, record, scales, acts, 1, 0, shape.down_row_groups(), out);
    } else {
        std::vector<moe::A16CpuBlock> blocks(static_cast<std::size_t>(shape.h_blocks()));
        std::vector<std::uint8_t> narrow(blocks.size());
        const int e                     = moe::encode_a16(h.data(), shape.intermediate, blocks.data(), narrow.data());
        const moe::A16CpuBlock* acts[1] = {blocks.data()};
        const std::uint8_t* flags[1]    = {narrow.data()};
        moe::down_rows_a16(kIsa, shape, record, scales, acts, flags, &e, 1, 0, shape.down_row_groups(), out);
    }
    if (t.f.down()) { t.add_down(id, h.data(), y.data()); }
    return y;
}

struct Job {
    int expert, ncols;
    unsigned adapted;
    Halves x, want;
};

// Jobs of one, three, eight and two columns with all, some and none of them adapted; `want(expert, taken, x)` is a
// column's output, `taken` the factors it takes (null: none).
template <class Want>
std::vector<Job> make_jobs(std::mt19937& rng, int hidden, const Factors& t, const Factors* left_out, const Want& want) {
    std::vector<Job> jobs;
    for (const auto& [ncols, adapted] : {std::pair{1, 1U}, std::pair{3, 5U}, std::pair{8, 0xFFU}, std::pair{2, 0U}}) {
        Job j{static_cast<int>(rng() % kExperts), ncols, adapted, fixtures::random_activations(rng, ncols, hidden), {}};
        j.want.reserve(static_cast<std::size_t>(ncols) * hidden);
        for (int c = 0; c < ncols; ++c) {
            const Halves out = want(j.expert, (adapted >> c & 1U) != 0 ? &t : left_out, &j.x[static_cast<std::size_t>(c) * hidden]);
            j.want.insert(j.want.end(), out.begin(), out.end());
        }
        jobs.push_back(std::move(j));
    }
    return jobs;
}

// The team's rounds over the jobs at every ISA and worker count. `options` is the bank's, `fill(job, expert)` its record.
template <class Fill>
void run_rounds(const char* name, moe::CpuExpertTeam::Options options, const Factors& t, const std::vector<Job>& jobs, const Fill& fill) {
    const auto hidden = static_cast<std::size_t>(options.shape.hidden);
    for (const auto isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        for (const int workers : {1, 5, 16}) {
            options.workers = workers, options.isa = isa, options.spin_iterations = 256, options.lora = true;
            moe::CpuExpertTeam team(options);
            for (int round = 0; round < 3; ++round) { // the middle one without an adapter: a team keeps nothing from a round
                std::vector<Halves> y;
                std::vector<moe::CpuExpertJob> run;
                for (const Job& j : jobs) { y.emplace_back(static_cast<std::size_t>(j.ncols) * hidden, 0xFFFF); }
                for (std::size_t k = 0; k < jobs.size(); ++k) {
                    moe::CpuExpertJob job;
                    fill(job, jobs[k].expert);
                    job.lora = &t.f, job.expert = jobs[k].expert, job.ncols = jobs[k].ncols;
                    job.adapted = round == 1 ? 0 : jobs[k].adapted;
                    for (int c = 0; c < job.ncols; ++c) {
                        job.x[c] = &jobs[k].x[static_cast<std::size_t>(c) * hidden];
                        job.y[c] = &y[k][static_cast<std::size_t>(c) * hidden];
                    }
                    run.push_back(job);
                }
                team.run(run);
                int wrong = 0, same = 0;
                for (std::size_t k = 0; k < jobs.size(); ++k) {
                    for (int c = 0; c < jobs[k].ncols; ++c) {
                        const auto at     = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(c) * hidden);
                        const bool equal  = std::equal(y[k].begin() + at, y[k].begin() + at + static_cast<std::ptrdiff_t>(hidden), jobs[k].want.begin() + at);
                        const bool wanted = round != 1 || (jobs[k].adapted >> c & 1U) == 0;
                        wrong += wanted && !equal;
                        same += !wanted && equal;
                    }
                }
                check(wrong == 0 && same == 0, std::string(name) + ", ISA " + std::to_string(static_cast<int>(isa)) + ", " + std::to_string(workers) + " workers, round " +
                                                   std::to_string(round) + ": " + std::to_string(wrong) + " columns differ, " + std::to_string(same) + " unadapted ones do not");
            }
        }
    }
}

void test_team(const char* name, const moe::ExpertShape& shape, bool a4, int gate, int up, int down, bool always = false) {
    std::mt19937 rng(static_cast<unsigned>(17 + shape.hidden + gate + down));
    Factors t(rng, shape.hidden, shape.intermediate, gate, up, down, true, false);
    if (always) { t.f.gate.always = gate / 2, t.f.up.always = up / 2, t.f.down_always = (down + 1) / 2; }
    const Factors kept = t.always_on();
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < kExperts; ++i) { pool.push_back(a4 ? fixtures::random_expert(rng, i == 1) : fixtures::random_a16_expert(rng, shape)); }
    const auto jobs = make_jobs(rng, shape.hidden, t, always ? &kept : nullptr, [&](int id, const Factors* taken, const std::uint16_t* x) {
        const fixtures::Expert& e = pool[static_cast<std::size_t>(id)];
        if (taken != nullptr) { return adapted_output(shape, e, a4, *taken, id, x); }
        Halves out(static_cast<std::size_t>(shape.hidden));
        const std::uint16_t* xs[1] = {x};
        std::uint16_t* ys[1]       = {out.data()};
        if (a4) {
            moe::expert_forward(moe::CpuIsa::kScalar, {e.record.data(), nullptr}, e.scales, 1, xs, ys);
        } else {
            moe::expert_forward_a16(moe::CpuIsa::kScalar, shape, {e.record.data(), nullptr}, e.scales, 1, xs, ys);
        }
        return out;
    });
    moe::CpuExpertTeam::Options options;
    options.shape      = shape;
    options.activation = a4 ? moe::ExpertActivation::kA4 : moe::ExpertActivation::kA16;
    run_rounds(name, options, t, jobs, [&](moe::CpuExpertJob& job, int id) {
        job.record = pool[static_cast<std::size_t>(id)].record.data();
        job.scales = pool[static_cast<std::size_t>(id)].scales;
    });
}

// A GGUF or block-FP8 bank: gate, up and down terms on the exact rows.
void test_team_ggml(const char* name, const moe::ExpertShape& shape, QType gate_up, QType down_type, bool shared, int gate, int up, int down) {
    std::mt19937 rng(static_cast<unsigned>(31 + shape.hidden + gate + static_cast<int>(gate_up)));
    const int hidden = shape.hidden, inter = shape.intermediate;
    const Factors t(rng, hidden, inter, gate, up, down, true, shared);
    const moe::GgmlExpertFormat format = records::format_of(gate_up, down_type, shape);
    const bool fp8                     = gate_up == QType::FP8_E4M3FN_B128;
    std::vector<std::vector<std::uint8_t>> pool;
    for (int i = 0; i < kExperts; ++i) {
        std::vector<std::uint8_t> record(2ULL * inter * format.gate_row_bytes + static_cast<std::size_t>(hidden) * format.down_row_bytes +
                                         (fp8 ? 3ULL * records::fp8_gate_tiles(shape) * 2 : 0));
        if (fp8) {
            records::random_fp8_record(shape, rng, record.data());
        } else {
            records::random_rows(gate_up, 2 * inter, hidden, rng, record.data());
            records::random_rows(down_type, hidden, inter, rng, record.data() + 2ULL * inter * format.gate_row_bytes);
        }
        pool.push_back(std::move(record));
    }
    int unchanged = 0; // adapted columns that the terms left as they were: then the case would prove nothing
    const auto jobs = make_jobs(rng, hidden, t, nullptr, [&](int id, const Factors* taken, const std::uint16_t* x) {
        const auto* record = pool[static_cast<std::size_t>(id)].data();
        if (taken == nullptr) { return records::oracle(shape, record, format, x); }
        const Halves terms = taken->terms(id, x);
        Halves h;
        Halves y = records::oracle(shape, record, format, x, terms.data(), &h);
        taken->add_down(id, h.data(), y.data());
        unchanged += y == records::oracle(shape, record, format, x);
        return y;
    });
    check(unchanged == 0, std::string(name) + ": " + std::to_string(unchanged) + " adapted columns equal the unadapted ones");
    moe::CpuExpertTeam::Options options;
    options.shape      = shape;
    options.activation = moe::ExpertActivation::kA16;
    options.ggml       = true;
    run_rounds(name, options, t, jobs, [&](moe::CpuExpertJob& job, int id) {
        job.record = pool[static_cast<std::size_t>(id)].data();
        job.ggml   = format;
    });
}

// An MXFP4 bank (Mistral 5 Nano): an up matrix and a down matrix, the up term before the clamped ReLU².
void test_team_mxfp4(const char* name, int up, int down) {
    const moe::ExpertShape& shape = moe::kMistral5Shape;
    std::mt19937 rng(static_cast<unsigned>(47 + up + down));
    const int hidden = shape.hidden, inter = shape.intermediate;
    const Factors t(rng, hidden, inter, 0, up, down, false, false);
    Halves relu2(65536);
    moe::mxfp4_relu2_table(16.0F, relu2.data());
    std::vector<mxfp4::Plain> ups, downs;
    std::vector<std::vector<std::uint8_t>> pool;
    for (int i = 0; i < kExperts; ++i) {
        ups.push_back(mxfp4::random_matrix(inter, hidden, 4, rng));
        downs.push_back(mxfp4::random_matrix(hidden, inter, 4, rng));
        pool.push_back(mxfp4::pack_record(shape, ups.back(), downs.back()));
    }
    int unchanged = 0;
    const auto jobs = make_jobs(rng, hidden, t, nullptr, [&](int id, const Factors* taken, const std::uint16_t* x) {
        const auto e = static_cast<std::size_t>(id);
        const Halves column(x, x + hidden);
        if (taken == nullptr) { return mxfp4::exact_expert(ups[e], downs[e], column, relu2); }
        const Halves terms = taken->terms(id, x);
        Halves h           = mxfp4::exact_rows(ups[e], column);
        for (std::size_t i = 0; i < h.size(); ++i) { h[i] = relu2[el::adapted(h[i], terms[i])]; }
        Halves y = mxfp4::exact_rows(downs[e], h);
        taken->add_down(id, h.data(), y.data());
        unchanged += y == mxfp4::exact_expert(ups[e], downs[e], column, relu2);
        return y;
    });
    check(unchanged == 0, std::string(name) + ": " + std::to_string(unchanged) + " adapted columns equal the unadapted ones");
    moe::CpuExpertTeam::Options options;
    options.shape      = shape;
    options.activation = moe::ExpertActivation::kA16;
    options.mxfp4      = true;
    run_rounds(name, options, t, jobs, [&](moe::CpuExpertJob& job, int id) { job.record = pool[static_cast<std::size_t>(id)].data(); });
}

} // namespace

INFERNIX_OP_TEST(expert_lora_cpu) {
    (void)argc, (void)argv;
    test_arithmetic("Flash-Next", 2560, 640, 1, 1, 1, true, false);
    test_arithmetic("Qwen4-35B", 2048, 512, 5, 32, 3, true, true);
    test_arithmetic("Qwen3.5-122B", 3072, 1024, 0, 16, 64, true, false);
    test_arithmetic("Mistral 5 Nano", 768, 4096, 0, 8, 4, false, false);
    test_arithmetic("Inkling 2 Mini, down alone", 2304, 1152, 0, 0, 2, true, true);
    test_arithmetic("Flash-Next", 2560, 640, 4, 5, 3, true, false, true);
    test_arithmetic("Mistral 5 Nano", 768, 4096, 0, 8, 4, false, true, true);
    test_team("W4A4 team, Flash-Next, always-on ranks", moe::kFlashNextShape, true, 4, 8, 2, true);
    test_team("W4A16 team, Flash-Next, always-on ranks", moe::kFlashNextShape, false, 0, 6, 3, true);
    test_team("W4A4 team, Flash-Next", moe::kFlashNextShape, true, 4, 8, 2);
    test_team("W4A16 team, Flash-Next", moe::kFlashNextShape, false, 1, 1, 1);
    test_team("W4A16 team, down alone", moe::kFlashNextShape, false, 0, 0, 1);
    test_team("W4A16 team, Qwen4-35B, no down part", moe::kQwen4_35BShape, false, 0, 16, 0);
    test_team_ggml("GGUF IQ3_S team, Flash-Next", moe::kFlashNextShape, QType::GGML_IQ3_S, QType::GGML_IQ4_NL, false, 3, 5, 2);
    test_team_ggml("block-FP8 team, Qwen4-35B", moe::kQwen4_35BShape, QType::FP8_E4M3FN_B128, QType::FP8_E4M3FN_B128, true, 5, 8, 3);
    test_team_mxfp4("MXFP4 team, Mistral 5 Nano", 8, 4);
    std::printf("%s\n", g_failures == 0 ? "expert_lora_cpu: passed" : "expert_lora_cpu: FAILED");
    return g_failures == 0 ? 0 : 1;
}
