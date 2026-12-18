// The CPU route of MXFP4 expert banks (src/ops/offloaded_sparse_moe/cpu/mxfp4_expert.h; Mistral 5's routed experts,
// docs/maintainer/mistral5_nano-design.md §9.8). Host-only.
//
// Records are packed here from plain rows into mxfp4_expert_rg16_v1's units (this file's packer; a checkpoint
// fixture's record from the converter's encoder must equal it byte for byte).
//
// Bits. Oracle: the scalar exact expert of ops/mxfp4/mxfp4_exact.h on the plain rows (infernix_mxfp4_exact_test
// qualifies it against a bignum): x encoded under its column exponent (canon::a16_value), the up rows rounded to BF16,
// the clamped ReLU², h encoded under its own exponent, the down rows. Every ISA this host runs, at every width 1-8, must
// return its bits for h and y: rows whose live scale words span 0-2, 26 and 27-32 binades (the vector ISAs' int64 and
// int128 rows), dead blocks with scale words 3 and 246, all-dead rows, columns whose blocks are narrow and wide, and a
// non-finite column (NaN outputs).
//
// Mathematics. Oracle: the expert in FP64 from independently decoded weights (E2M1 value times 2^(e - 127)) over the
// BF16 inputs as given. Criteria, fixed before the first run, on every finite output of the route at eight columns:
//   U  each up output u (before the activation) within half a BF16 ulp + 2^-24 |u| + 2^(emax - 148) sum_k |w_k| of the
//      FP64 product over x: the A16 encoding's rounding of each x element to a multiple of 2^(emax - 147), then one
//      binary32 and one BF16 rounding;
//   Y  each output within the same bound of the FP64 down product over the route's own BF16 h, with h's exponent.
// The run prints the worst ratio to each bound, the largest share of a bound the A16 term takes, and the outputs'
// relative L2 error against the FP64 chain (u rounded to BF16, the clamped ReLU², the FP64 down product).
//
// Team. The worker team's MXFP4 round (CpuExpertTeam::Options::mxfp4) at 1, 3 and 16 workers gives the kernels'
// bits for six jobs of 1-8 columns over three experts; the team refuses MXFP4 at another geometry and Mistral 5's
// geometry without MXFP4.
//
// INFERNIX_MXFP4_EXPERT_FIXTURE (optional; directories separated by ';'): checkpoint experts written by
// `python -m tools.mistral5.expert_fixture` (up.bin, down.bin, record.bin), e.g. layer 5's expert 74 (279 down rows
// spanning 27-32 binades) and layer 30's expert 1 (an ordinary one).

#include "ops/op_family.h"
#include "ops/common/canonical_math.h"
#include "ops/mxfp4/mxfp4_exact.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace moe   = infernix::ops::offloaded_moe;
namespace canon = infernix::ops::canon;
namespace mx    = infernix::mxfp4;

namespace {

int g_failures = 0;
constexpr float kClamp = 16.0F;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// A matrix as plain rows: codes [rows, k / 2] (even element in the low nibble), scale words [rows, k / 32].
struct Plain {
    int rows = 0, k = 0;
    std::vector<std::uint8_t> codes, scales;
    [[nodiscard]] unsigned code(int r, int j) const {
        return (codes[static_cast<std::size_t>(r) * k / 2 + j / 2] >> (4 * (j % 2))) & 15U;
    }
};

// The rg16 units of a plain matrix: row group g, block b at (g * blocks + b) * 272; byte 32 q + 4 i + kk holds element
// 32 b + 4 q + kk of rows 16 g + i (low nibble) and 16 g + 8 + i (high), byte 256 + r row 16 g + r's scale word.
void pack(const Plain& m, std::uint8_t* out) {
    const int blocks = m.k / 32;
    for (int g = 0; g < m.rows / 16; ++g) {
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* unit = out + (static_cast<std::size_t>(g) * blocks + b) * moe::kMxfp4UnitBytes;
            for (int q = 0; q < 8; ++q) {
                for (int i = 0; i < 8; ++i) {
                    for (int kk = 0; kk < 4; ++kk) {
                        const int j = 32 * b + 4 * q + kk;
                        unit[32 * q + 4 * i + kk] =
                            static_cast<std::uint8_t>(m.code(16 * g + i, j) | (m.code(16 * g + 8 + i, j) << 4));
                    }
                }
            }
            for (int r = 0; r < 16; ++r) { unit[256 + r] = m.scales[static_cast<std::size_t>(16 * g + r) * blocks + b]; }
        }
    }
}

// Random rows; every eighth row's live words span `wide` binades (block 0 at the top), every ninth has dead blocks with
// words 3 and 246, every 37th is all dead.
Plain random_matrix(int rows, int k, int wide, std::mt19937& rng) {
    Plain m{rows, k, std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * k / 2),
            std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * k / 32)};
    for (auto& c : m.codes) { c = static_cast<std::uint8_t>(rng()); }
    const int blocks = k / 32;
    for (int r = 0; r < rows; ++r) {
        std::uint8_t* s = &m.scales[static_cast<std::size_t>(r) * blocks];
        std::uint8_t* c = &m.codes[static_cast<std::size_t>(r) * k / 2];
        for (int b = 0; b < blocks; ++b) { s[b] = static_cast<std::uint8_t>(118 + rng() % 3); }
        if (r % 8 == 3) {
            s[0] = static_cast<std::uint8_t>(118 + wide);
            c[0] |= 0x01;
            s[1] = 118;
            c[16] |= 0x01;
        }
        if (r % 9 == 4) {
            for (int b = 2; b < blocks; b += 3) {
                std::memset(c + 16 * b, b % 2 ? 0x88 : 0x00, 16);
                s[b] = static_cast<std::uint8_t>(b % 4 == 0 ? 3 : 246);
            }
        }
        if (r % 37 == 5) {
            for (int i = 0; i < k / 2; ++i) { c[i] &= 0x88U; }
        }
    }
    return m;
}

std::vector<std::int32_t> canonical_x(const std::vector<std::uint16_t>& v, int& emax) {
    emax = canon::a16_column_exponent(v.data(), static_cast<int>(v.size()));
    std::vector<std::int32_t> x(v.size(), 0);
    if (emax != canon::kA16NonFinite) {
        for (std::size_t j = 0; j < v.size(); ++j) { x[j] = canon::a16_value(v[j], emax); }
    }
    return x;
}

// The exact route's BF16 outputs of every row of `m` against one column (before any activation).
std::vector<std::uint16_t> exact_rows(const Plain& m, const std::vector<std::uint16_t>& v) {
    int emax         = 0;
    const auto x     = canonical_x(v, emax);
    const int blocks = m.k / 32;
    std::vector<std::uint16_t> y(m.rows);
    for (int r = 0; r < m.rows; ++r) {
        const std::uint8_t* c = &m.codes[static_cast<std::size_t>(r) * m.k / 2];
        const std::uint8_t* s = &m.scales[static_cast<std::size_t>(r) * blocks];
        const int e           = mx::ref_exponent(c, s, blocks);
        y[r]                  = mx::output_bf16(mx::row_dot(c, s, x.data(), m.k, e), e, emax);
    }
    return y;
}

// Columns: N(0, 1) (mostly narrow blocks), a 40-binade range (wide blocks), and column 4 with a NaN.
std::vector<std::vector<std::uint16_t>> make_columns(int k, int n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::uniform_int_distribution<int> e(-30, 10);
    std::vector<std::vector<std::uint16_t>> cols(n, std::vector<std::uint16_t>(k));
    for (int c = 0; c < n; ++c) {
        for (int j = 0; j < k; ++j) {
            cols[c][j] = canon::f32_to_bf16_rn(c % 3 == 1 ? std::ldexp(nd(rng), e(rng)) : nd(rng));
        }
        if (c == 4) { cols[c][k / 2] = 0x7FC1U; }
    }
    return cols;
}

struct Encoded {
    std::vector<std::vector<moe::A16CpuBlock>> blocks;
    std::vector<std::vector<std::uint8_t>> narrow;
    std::vector<int> emax;
    std::vector<const moe::A16CpuBlock*> ptrs;
    std::vector<const std::uint8_t*> narrow_ptrs;
};

Encoded encode(const std::vector<std::vector<std::uint16_t>>& cols, int n) {
    Encoded e;
    const int k = static_cast<int>(cols[0].size());
    e.blocks.assign(n, std::vector<moe::A16CpuBlock>(k / 16));
    e.narrow.assign(n, std::vector<std::uint8_t>(k / 16));
    e.emax.resize(n);
    for (int c = 0; c < n; ++c) {
        e.emax[c] = moe::encode_a16(cols[c].data(), k, e.blocks[c].data(), e.narrow[c].data());
        e.ptrs.push_back(e.blocks[c].data());
        e.narrow_ptrs.push_back(e.narrow[c].data());
    }
    return e;
}

// ---------------------------------------------------------------------------- the FP64 oracle

double bf16_value(std::uint16_t b) { return static_cast<double>(canon::bf16_to_f32(b)); }

double bf16_half_ulp(double v) {
    const double a = std::fabs(v);
    const int e    = a < 0x1p-126 ? -126 : std::ilogb(a);
    return std::ldexp(1.0, e - 8); // BF16 keeps 8 significant bits
}

// A matrix decoded by table: w[r * k + j] = E2M1 value * 2^(e - 127).
std::vector<double> decode(const Plain& m) {
    static const double kValue[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    std::vector<double> w(static_cast<std::size_t>(m.rows) * m.k);
    for (int r = 0; r < m.rows; ++r) {
        for (int j = 0; j < m.k; ++j) {
            const unsigned c = m.code(r, j);
            const double v   = std::ldexp(kValue[c & 7U], m.scales[static_cast<std::size_t>(r) * (m.k / 32) + j / 32] - 127);
            w[static_cast<std::size_t>(r) * m.k + j] = (c & 8U) != 0 ? -v : v;
        }
    }
    return w;
}

struct Fp64Stats {
    double worst      = 0; // the largest |route - FP64| / bound
    double a16_share  = 0; // the largest share of a bound the A16 term takes
    double a16_worst  = 0; // the largest ratio among outputs whose bound is mostly the A16 term
    std::int64_t outputs = 0, a16_outputs = 0;
};

// Each finite route output `got[r]` against the FP64 product of row r over `v` (BF16), with the U/Y bound.
void fp64_rows(const std::vector<double>& w, int rows, int k, const std::vector<std::uint16_t>& v,
               const std::vector<std::uint16_t>& got, Fp64Stats& stats, std::vector<double>* exact = nullptr) {
    const int emax = canon::a16_column_exponent(v.data(), k);
    if (emax == canon::kA16NonFinite) { return; }
    std::vector<double> x(k);
    for (int j = 0; j < k; ++j) { x[j] = bf16_value(v[j]); }
    if (exact != nullptr) { exact->assign(rows, 0.0); }
    for (int r = 0; r < rows; ++r) {
        double sum = 0, magnitude = 0;
        const double* wr = &w[static_cast<std::size_t>(r) * k];
        for (int j = 0; j < k; ++j) {
            sum += wr[j] * x[j];
            magnitude += std::fabs(wr[j]);
        }
        if (exact != nullptr) { (*exact)[r] = sum; }
        const double route = bf16_value(got[r]);
        if (!std::isfinite(route)) {
            check(false, "a finite column gave a non-finite output");
            continue;
        }
        const double scale = std::max(std::fabs(route), std::fabs(sum));
        const double a16   = std::ldexp(magnitude, emax - 148);
        const double bound = bf16_half_ulp(scale) + 0x1p-24 * scale + a16 + 0x1p-60 * magnitude;
        stats.worst        = std::max(stats.worst, std::fabs(route - sum) / bound);
        stats.a16_share    = std::max(stats.a16_share, a16 / bound);
        if (a16 > 0.5 * bound) {
            stats.a16_worst = std::max(stats.a16_worst, std::fabs(route - sum) / bound);
            ++stats.a16_outputs;
        }
        ++stats.outputs;
    }
}

// U, Y and the chain error of one expert's route outputs at eight columns (h and y from the route).
void check_fp64(const Plain& up, const Plain& down, const std::vector<std::vector<std::uint16_t>>& xs,
                const std::vector<std::vector<std::uint16_t>>& h, const std::vector<std::vector<std::uint16_t>>& y,
                const std::vector<std::uint16_t>& relu2, const std::string& label) {
    const std::vector<double> wu = decode(up), wd = decode(down);
    Fp64Stats u_stats, y_stats;
    double err2 = 0, ref2 = 0;
    for (std::size_t c = 0; c < xs.size(); ++c) {
        const std::vector<std::uint16_t> u = exact_rows(up, xs[c]); // the route's u (its h is relu2[u], bit-checked)
        std::vector<double> u64;
        fp64_rows(wu, up.rows, up.k, xs[c], u, u_stats, &u64);
        fp64_rows(wd, down.rows, down.k, h[c], y[c], y_stats);
        if (u64.empty()) { continue; }
        // The FP64 chain: u rounded to BF16 at the model's rounding point, the clamped ReLU², the FP64 down product.
        std::vector<std::uint16_t> h_chain(up.rows);
        for (int r = 0; r < up.rows; ++r) { h_chain[r] = relu2[canon::f32_to_bf16_rn(static_cast<float>(u64[r]))]; }
        std::vector<double> y64;
        Fp64Stats unused;
        fp64_rows(wd, down.rows, down.k, h_chain, y[c], unused, &y64);
        for (int r = 0; r < down.rows; ++r) {
            const double d = bf16_value(y[c][r]) - y64[r];
            err2 += d * d;
            ref2 += y64[r] * y64[r];
        }
    }
    std::printf("%s: FP64 U worst %.3f over %lld up outputs (%lld mostly A16-bound: worst %.3f); Y worst %.3f over %lld "
                "outputs (%lld mostly A16-bound: worst %.3f); chain relative L2 %.3g\n",
                label.c_str(), u_stats.worst, static_cast<long long>(u_stats.outputs),
                static_cast<long long>(u_stats.a16_outputs), u_stats.a16_worst, y_stats.worst,
                static_cast<long long>(y_stats.outputs), static_cast<long long>(y_stats.a16_outputs), y_stats.a16_worst,
                std::sqrt(err2 / std::max(ref2, 1e-300)));
    check(u_stats.outputs > 0 && u_stats.worst <= 1.0, label + ": U, every up output within its bound of the FP64 product");
    check(y_stats.outputs > 0 && y_stats.worst <= 1.0, label + ": Y, every output within its bound of the FP64 product");
}

// ---------------------------------------------------------------------------- the route

// The whole expert on every ISA at widths 1..8 against the exact expert (h and y bits), then the FP64 criteria.
void check_expert(const moe::ExpertShape& shape, const Plain& up, const Plain& down, const std::string& label,
                  const std::vector<std::uint16_t>& relu2, std::mt19937& rng, const std::vector<std::uint8_t>* stored) {
    std::vector<std::uint8_t> record(moe::mxfp4_record_bytes(shape));
    pack(up, record.data());
    pack(down, record.data() + moe::mxfp4_up_bytes(shape));
    if (stored != nullptr) {
        check(stored->size() >= record.size() && std::memcmp(stored->data(), record.data(), record.size()) == 0,
              label + ": the converter's record differs from this test's packing");
    }
    const auto xs = make_columns(shape.hidden, moe::kMaxColumns, rng);
    std::vector<std::vector<std::uint16_t>> h_ref(moe::kMaxColumns), y_ref(moe::kMaxColumns);
    for (int c = 0; c < moe::kMaxColumns; ++c) {
        h_ref[c] = exact_rows(up, xs[c]);
        for (auto& v : h_ref[c]) { v = relu2[v]; }
        y_ref[c] = exact_rows(down, h_ref[c]);
    }
    int isas = 0;
    std::vector<std::vector<std::uint16_t>> h_last, y_last;
    for (const moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        ++isas;
        for (int n = 1; n <= moe::kMaxColumns; ++n) {
            const Encoded x = encode(xs, n);
            std::vector<std::vector<std::uint16_t>> h(n, std::vector<std::uint16_t>(shape.intermediate));
            std::vector<std::uint16_t*> hp;
            for (auto& v : h) { hp.push_back(v.data()); }
            moe::mxfp4_up(isa, shape, record.data(), x.ptrs.data(), x.narrow_ptrs.data(), x.emax.data(), n, 0,
                          shape.intermediate / 16, relu2.data(), hp.data());
            const Encoded he = encode(h, n);
            std::vector<std::vector<std::uint16_t>> y(n, std::vector<std::uint16_t>(shape.hidden));
            std::vector<std::uint16_t*> yp;
            for (auto& v : y) { yp.push_back(v.data()); }
            moe::mxfp4_down(isa, shape, record.data(), he.ptrs.data(), he.narrow_ptrs.data(), he.emax.data(), n, 0,
                            shape.hidden / 16, yp.data());
            for (int c = 0; c < n; ++c) {
                int bad_h = 0, bad_y = 0;
                for (int i = 0; i < shape.intermediate; ++i) { bad_h += h[c][i] != h_ref[c][i]; }
                for (int i = 0; i < shape.hidden; ++i) { bad_y += y[c][i] != y_ref[c][i]; }
                if (bad_h != 0 || bad_y != 0) {
                    char what[192];
                    std::snprintf(what, sizeof what, "%s, %s, width %d, column %d: %d h and %d y values differ from the exact expert",
                                  label.c_str(), moe::cpu_isa_name(isa), n, c, bad_h, bad_y);
                    check(false, what);
                }
            }
            if (n == moe::kMaxColumns) {
                h_last = h;
                y_last = y;
            }
        }
    }
    std::printf("%s: %d ISAs x widths 1-8 checked against the exact expert\n", label.c_str(), isas);
    check_fp64(up, down, xs, h_last, y_last, relu2, label);
}

bool read_plain(const std::string& path, Plain& m) {
    std::ifstream in(path, std::ios::binary);
    std::int32_t header[2] = {};
    in.read(reinterpret_cast<char*>(header), sizeof header);
    if (!in || header[0] <= 0 || header[0] % 16 != 0 || header[1] <= 0 || header[1] % 32 != 0) { return false; }
    m.rows = header[0];
    m.k    = header[1];
    m.codes.resize(static_cast<std::size_t>(m.rows) * m.k / 2);
    m.scales.resize(static_cast<std::size_t>(m.rows) * m.k / 32);
    in.read(reinterpret_cast<char*>(m.codes.data()), static_cast<std::streamsize>(m.codes.size()));
    in.read(reinterpret_cast<char*>(m.scales.data()), static_cast<std::streamsize>(m.scales.size()));
    return static_cast<bool>(in);
}

std::vector<std::uint8_t> read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void check_team(const std::vector<std::uint16_t>& relu2, std::mt19937& rng) {
    const moe::ExpertShape shape = moe::kMistral5Shape;
    const moe::CpuIsa isa        = moe::best_cpu_isa();
    std::vector<std::vector<std::uint8_t>> records;
    for (const int wide : {2, 32, 27}) {
        records.emplace_back(moe::mxfp4_record_bytes(shape));
        pack(random_matrix(shape.intermediate, shape.hidden, wide, rng), records.back().data());
        pack(random_matrix(shape.hidden, shape.intermediate, wide, rng), records.back().data() + moe::mxfp4_up_bytes(shape));
    }
    const int widths[] = {1, 3, 8, 2, 5, 1};
    constexpr int kJobs = 6;
    std::vector<std::vector<std::vector<std::uint16_t>>> xs(kJobs), want(kJobs);
    std::vector<moe::CpuExpertJob> jobs(kJobs);
    for (int j = 0; j < kJobs; ++j) {
        const int n           = widths[j];
        const auto& record    = records[static_cast<std::size_t>(j) % records.size()];
        xs[static_cast<std::size_t>(j)] = make_columns(shape.hidden, n, rng);
        const Encoded x = encode(xs[static_cast<std::size_t>(j)], n);
        std::vector<std::vector<std::uint16_t>> h(n, std::vector<std::uint16_t>(shape.intermediate));
        std::vector<std::uint16_t*> hp;
        for (auto& v : h) { hp.push_back(v.data()); }
        moe::mxfp4_up(isa, shape, record.data(), x.ptrs.data(), x.narrow_ptrs.data(), x.emax.data(), n, 0,
                      shape.intermediate / 16, relu2.data(), hp.data());
        const Encoded he = encode(h, n);
        auto& y = want[static_cast<std::size_t>(j)];
        y.assign(n, std::vector<std::uint16_t>(shape.hidden));
        std::vector<std::uint16_t*> yp;
        for (auto& v : y) { yp.push_back(v.data()); }
        moe::mxfp4_down(isa, shape, record.data(), he.ptrs.data(), he.narrow_ptrs.data(), he.emax.data(), n, 0,
                        shape.hidden / 16, yp.data());
        jobs[static_cast<std::size_t>(j)].record = record.data();
        jobs[static_cast<std::size_t>(j)].ncols  = n;
        for (int c = 0; c < n; ++c) { jobs[static_cast<std::size_t>(j)].x[c] = xs[static_cast<std::size_t>(j)][c].data(); }
    }
    for (const int workers : {1, 3, 16}) {
        moe::CpuExpertTeam::Options options;
        options.workers    = workers;
        options.isa        = isa;
        options.max_jobs   = kJobs;
        options.activation = moe::ExpertActivation::kA16;
        options.shape      = shape;
        options.mxfp4      = true;
        moe::CpuExpertTeam team(options);
        std::vector<std::vector<std::uint16_t>> out(static_cast<std::size_t>(kJobs) * moe::kMaxColumns,
                                                    std::vector<std::uint16_t>(shape.hidden, 0xFFFFU));
        for (int j = 0; j < kJobs; ++j) {
            for (int c = 0; c < widths[j]; ++c) { jobs[static_cast<std::size_t>(j)].y[c] = out[static_cast<std::size_t>(j) * moe::kMaxColumns + c].data(); }
        }
        team.run(jobs);
        int bad = 0;
        for (int j = 0; j < kJobs; ++j) {
            for (int c = 0; c < widths[j]; ++c) {
                bad += out[static_cast<std::size_t>(j) * moe::kMaxColumns + c] != want[static_cast<std::size_t>(j)][c];
            }
        }
        check(bad == 0, "the team's MXFP4 round at " + std::to_string(workers) + " workers differs from the kernels in " +
                            std::to_string(bad) + " columns");
    }
    const auto refused = [](moe::CpuExpertTeam::Options options) {
        try {
            moe::CpuExpertTeam team(options);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    moe::CpuExpertTeam::Options flash;
    flash.activation = moe::ExpertActivation::kA16;
    flash.mxfp4      = true;
    check(refused(flash), "an MXFP4 team at Flash-Next's geometry must be refused");
    moe::CpuExpertTeam::Options plain;
    plain.activation = moe::ExpertActivation::kA16;
    plain.shape      = moe::kMistral5Shape;
    check(refused(plain), "Mistral 5's geometry without MXFP4 must be refused");
    std::printf("team: the MXFP4 round at 1, 3 and 16 workers gives the kernels' bits\n");
}

void check_refusals(const std::vector<std::uint16_t>& relu2) {
    std::vector<std::uint8_t> record(moe::mxfp4_record_bytes(moe::kMistral5Shape));
    moe::A16CpuBlock blocks[48]{};
    std::uint8_t narrow[48]{};
    const moe::A16CpuBlock* x[1] = {blocks};
    const std::uint8_t* xn[1]    = {narrow};
    const int emax[1]            = {1};
    std::uint16_t h[16];
    std::uint16_t* hp[1] = {h};
    bool refused         = false;
    try {
        moe::mxfp4_up(moe::CpuIsa::kScalar, moe::kMistral5Shape, record.data(), x, xn, emax, 9, 0, 1, relu2.data(), hp);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "nine columns must be refused");
    refused = false;
    try {
        moe::mxfp4_up(moe::CpuIsa::kScalar, moe::kMistral5Shape, record.data(), x, xn, emax, 1, 256, 257, relu2.data(), hp);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "up rows beyond the intermediate size must be refused");
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_mxfp4_cpu) {
    try {
        std::mt19937 rng(20261218);
        const moe::ExpertShape shape = moe::kMistral5Shape;
        std::vector<std::uint16_t> relu2(65536);
        moe::mxfp4_relu2_table(kClamp, relu2.data());
        for (unsigned u = 0; u < 65536; u += 97) {
            check(relu2[u] == mx::expert_relu2_bf16(static_cast<std::uint16_t>(u), kClamp), "the activation table");
        }
        for (const int wide : {2, 26, 27, 32}) {
            const Plain up   = random_matrix(shape.intermediate, shape.hidden, wide, rng);
            const Plain down = random_matrix(shape.hidden, shape.intermediate, wide, rng);
            check_expert(shape, up, down, "random expert, spread " + std::to_string(wide), relu2, rng, nullptr);
        }
        if (const char* list = std::getenv("INFERNIX_MXFP4_EXPERT_FIXTURE"); list != nullptr && *list != '\0') {
            std::stringstream dirs(list);
            for (std::string dir; std::getline(dirs, dir, ';');) {
                if (dir.empty()) { continue; }
                Plain up, down;
                const auto stored = read_all(dir + "/record.bin");
                if (!read_plain(dir + "/up.bin", up) || !read_plain(dir + "/down.bin", down) || up.rows != shape.intermediate ||
                    up.k != shape.hidden || down.rows != shape.hidden || down.k != shape.intermediate || stored.empty()) {
                    check(false, dir + ": expected up.bin, down.bin and record.bin of Mistral 5's geometry");
                    continue;
                }
                check_expert(shape, up, down, "checkpoint expert " + dir, relu2, rng, &stored);
            }
        }
        check_team(relu2, rng);
        check_refusals(relu2);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d MXFP4 CPU expert checks failed\n", g_failures);
        return 1;
    }
    std::printf("MXFP4 CPU experts: every ISA and width bit-equal to the exact expert, within U and Y of FP64\n");
    return 0;
}
