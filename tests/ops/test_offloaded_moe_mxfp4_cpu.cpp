// The CPU route of MXFP4 expert banks (src/ops/offloaded_sparse_moe/cpu/mxfp4_expert.h; Mistral 5's routed experts,
// docs/maintainer/mistral5_nano-design.md §9.8). Host-only.
//
// Records are packed from plain rows into mxfp4_expert_rg16_v1's units by mxfp4_expert_fixtures.h's packer (a
// checkpoint fixture's record from the converter's encoder must equal it byte for byte).
//
// Bits. Oracle: the scalar exact expert of ops/mxfp4/mxfp4_exact.h on the plain rows (infernix_mxfp4_exact_test
// qualifies it against a bignum): x encoded under its column exponent (canon::a16_value), the up rows rounded to BF16,
// the clamped ReLU², h encoded under its own exponent, the down rows. Every ISA this host runs, at every width 1-8, must
// return its bits for h and y: rows whose live scale words span 0-2, 26, 27-32 and 88 binades (the vector ISAs' int64
// rows and the int128 ones, 88 near the converter's limit of 90 with sums past int64), dead blocks with scale words 3
// and 246, all-dead rows, columns whose blocks are narrow and wide, columns mostly of zeros (as the clamped ReLU² leaves
// them), and a non-finite column (NaN outputs). Each with the blocks' zero quads marked (mxfp4_encode) and without.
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
// The tall form (mxfp4_tall.h). Every code and live scale word of a raised down matrix lies where the format says, with
// each row's reference. The down rows from it (pack_live, band_sums over uneven parts of the blocks, round_band) give the
// same oracle's bits on every ISA at every width, over h as the route leaves it and over columns of which one unit in
// seven, and none, is live.
//
// MXFP8 inputs. mxfp8_round against a search of every E4M3 value.
//
// Team. The worker team's MXFP4 round (CpuExpertTeam::Options::mxfp4) at 1, 3 and 16 workers gives the kernels'
// bits for eight jobs of 1-8 columns over three experts, some reading the same input columns in another order or one of
// them twice, as given and rounded to MXFP8, two rounds in a row, with the down matrices as stored and in the tall
// form. It refuses MXFP4 at another
// geometry and Mistral 5's
// geometry without MXFP4.
//
// INFERNIX_MXFP4_EXPERT_FIXTURE (optional; directories separated by ';'): checkpoint experts written by
// `python -m tools.mistral5.expert_fixture` (up.bin, down.bin, record.bin), e.g. layer 5's expert 74 (279 down rows
// spanning 27-32 binades) and layer 30's expert 1 (an ordinary one).

#include "ops/op_family.h"
#include "ops/mxfp4_expert_fixtures.h"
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
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace moe   = infernix::ops::offloaded_moe;
namespace canon = infernix::ops::canon;
namespace mx    = infernix::mxfp4;
using namespace infernix::test::mxfp4_fixtures;

namespace {

int g_failures = 0;
constexpr float kClamp = 16.0F;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// Columns: N(0, 1) (mostly narrow blocks), a 40-binade range (wide blocks), column 3 the largest
// significand throughout, column 4 with a NaN, and from column 5 on four elements of five zero.
std::vector<std::vector<std::uint16_t>> make_columns(int k, int n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::uniform_int_distribution<int> e(-30, 10);
    std::vector<std::vector<std::uint16_t>> cols(n, std::vector<std::uint16_t>(k));
    for (int c = 0; c < n; ++c) {
        for (int j = 0; j < k; ++j) {
            cols[c][j] = canon::f32_to_bf16_rn(c % 3 == 1 ? std::ldexp(nd(rng), e(rng)) : nd(rng));
        }
        if (c == 3) { std::fill(cols[c].begin(), cols[c].end(), std::uint16_t{0x3FFFU}); }
        if (c == 4) { cols[c][k / 2] = 0x7FC1U; }
        if (c > 4) { for (auto& v : cols[c]) { if (rng() % 5 != 0) { v = 0; } } }
    }
    return cols;
}

// `m` with rows as a checkpoint's in three row groups of four: every scale word, of zero codes too,
// within `spread` binades. The first group's codes are the largest, +12 or -12 doubled.
Plain plain_rows(Plain m, int spread, std::mt19937& rng) {
    const int blocks = m.k / 32;
    for (int r = 0; r < m.rows; ++r) {
        if (r / 16 % 4 == 3) { continue; }
        std::uint8_t* words = &m.scales[static_cast<std::size_t>(r) * blocks];
        for (int b = 0; b < blocks; ++b) {
            words[b] = static_cast<std::uint8_t>(118 + rng() % static_cast<unsigned>(spread + 1));
        }
        if (r < 16) {
            std::fill_n(&m.codes[static_cast<std::size_t>(r) * m.k / 2], m.k / 2,
                        static_cast<std::uint8_t>(r % 2 != 0 ? 0xFF : 0x77));
        }
    }
    return m;
}

// Row groups whose rows all span at most three binades: those the kernels take with their scales in
// the weights.
int flat_groups(const Plain& m) {
    const int blocks = m.k / 32;
    int flat         = 0;
    for (int g = 0; g < m.rows / 16; ++g) {
        int widest = 0;
        for (int r = 16 * g; r < 16 * g + 16; ++r) {
            const auto [least, most] =
                std::minmax_element(&m.scales[static_cast<std::size_t>(r) * blocks],
                                    &m.scales[static_cast<std::size_t>(r) * blocks] + blocks);
            widest = std::max(widest, *most - *least);
        }
        flat += widest <= 3;
    }
    return flat;
}

struct Encoded {
    std::vector<std::vector<moe::A16CpuBlock>> blocks;
    std::vector<std::vector<std::uint8_t>> narrow;
    std::vector<int> emax;
    std::vector<const moe::A16CpuBlock*> ptrs;
    std::vector<const std::uint8_t*> narrow_ptrs;
    std::vector<moe::UpQuads> quads; // an up input's
    std::vector<const moe::UpQuads*> quad_ptrs;
};

Encoded encode(const std::vector<std::vector<std::uint16_t>>& cols, int n, bool zeros,
               moe::CpuIsa isa = moe::CpuIsa::kScalar) {
    Encoded e;
    const int k = static_cast<int>(cols[0].size());
    e.blocks.assign(n, std::vector<moe::A16CpuBlock>(k / 16));
    e.narrow.assign(n, std::vector<std::uint8_t>(k / 16));
    e.emax.resize(n);
    for (int c = 0; c < n; ++c) {
        const auto encoder = zeros ? moe::mxfp4_encode : moe::encode_a16;
        e.emax[c] = encoder(cols[c].data(), k, e.blocks[c].data(), e.narrow[c].data());
        e.ptrs.push_back(e.blocks[c].data());
        e.narrow_ptrs.push_back(e.narrow[c].data());
    }
    if (k == moe::kMistral5Shape.hidden) {
        e.quads.resize(n);
        std::memset(static_cast<void*>(e.quads.data()), 0xA5,
                    sizeof(moe::UpQuads) * e.quads.size());
        for (int c = 0; c < n; ++c) {
            moe::mxfp4_up_quads(isa, e.ptrs[c], e.quads[c]);
            e.quad_ptrs.push_back(&e.quads[c]);
        }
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

void check_tall(const moe::ExpertShape& shape, const Plain& down, const std::vector<std::vector<std::uint16_t>>& h,
                const std::string& label);

// The whole expert on every ISA at widths 1..8 against the exact expert (h and y bits), then the FP64 criteria and the
// down matrix in the tall form.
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
        for (int pass = 0; pass < 2 * moe::kMaxColumns; ++pass) {
            const int n      = pass / 2 + 1;
            const bool zeros = pass % 2 != 0;
            const Encoded x  = encode(xs, n, zeros, isa);
            std::vector<std::vector<std::uint16_t>> h(n, std::vector<std::uint16_t>(shape.intermediate));
            std::vector<std::uint16_t*> hp;
            for (auto& v : h) { hp.push_back(v.data()); }
            // Both ways through the up rows: pairs of columns, and one unpacking for all of them.
            moe::mxfp4_up(isa, shape, record.data(), x.ptrs.data(), x.narrow_ptrs.data(),
                          zeros ? x.quad_ptrs.data() : nullptr, x.emax.data(), n, 0,
                          shape.intermediate / 16, relu2.data(), hp.data());
            const Encoded he = encode(h, n, zeros);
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
                    std::snprintf(what, sizeof what, "%s, %s, width %d, zeros %smarked, column %d: %d h and %d y values differ from the exact expert",
                                  label.c_str(), moe::cpu_isa_name(isa), n, zeros ? "" : "un", c, bad_h, bad_y);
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
    check_tall(shape, down, h_ref, label);
    auto sparse = make_columns(shape.intermediate, moe::kMaxColumns, rng);
    for (auto& column : sparse) {
        for (auto& v : column) {
            if (rng() % 7 != 0) { v = 0; }
        }
    }
    std::fill(sparse[2].begin(), sparse[2].end(), std::uint16_t{0});
    check_tall(shape, down, sparse, label + ", sparse columns");
    check_fp64(up, down, xs, h_last, y_last, relu2, label);

    // A prompt's misses share input columns but own separate output rows. Exercise
    // scratch reuse with varying widths and a final single-column job. Compare
    // the actual team directly with the plain matrices' exact products above.
    constexpr int count = 35;
    std::vector<std::uint8_t> refs(shape.hidden);
    moe::tall::raise_down_matrix(shape, record.data(), refs.data());
    moe::CpuExpertTeam team({.workers = 16, .max_jobs = count, .activation = moe::ExpertActivation::kA16,
                             .mxfp4 = true, .mxfp4_clamp = kClamp, .mxfp4_tall = true, .shape = shape});
    std::vector<moe::CpuExpertJob> jobs(count);
    std::vector<std::vector<std::uint16_t>> out(count * moe::kMaxColumns, std::vector<std::uint16_t>(shape.hidden, 0xFFFF));
    for (int j = 0; j < count; ++j) {
        auto& job = jobs[j];
        job.record = record.data();
        job.refs = refs.data();
        job.ncols = j == count - 1 ? 1 : 1 + j % moe::kMaxColumns;
        for (int c = 0; c < job.ncols; ++c) {
            job.x[c] = xs[(j + c) % moe::kMaxColumns].data();
            job.y[c] = out[j * moe::kMaxColumns + c].data();
        }
    }
    jobs.back().ncols = 0;
    bool refused = false;
    try { team.run(jobs); } catch (const std::invalid_argument&) { refused = true; }
    check(refused && out.front().front() == 0xFFFF, label + ": a bad late job partially ran");
    jobs.back().ncols = 1;
    team.run(jobs);
    for (int j = 0; j < count; ++j) {
        for (int c = 0; c < jobs[j].ncols; ++c) {
            check(out[j * moe::kMaxColumns + c] == y_ref[(j + c) % moe::kMaxColumns],
                  label + ": prompt team differs from exact expert");
        }
    }
}

// The tall form of one down matrix: where its bytes lie, and its rows' products with `h`'s columns against `want`.
void check_tall(const moe::ExpertShape& shape, const Plain& down, const std::vector<std::vector<std::uint16_t>>& h,
                const std::string& label) {
    namespace tall = moe::tall;
    std::vector<std::uint8_t> record(moe::mxfp4_record_bytes(shape), 0x5A), refs(shape.hidden, 0x5A);
    pack(down, record.data() + moe::mxfp4_up_bytes(shape));
    tall::raise_down_matrix(shape, record.data(), refs.data());
    check(std::all_of(record.begin(), record.begin() + static_cast<std::ptrdiff_t>(moe::mxfp4_up_bytes(shape)),
                      [](std::uint8_t v) { return v == 0x5A; }), label + ": raising the down matrix changed the up matrix");
    const int blocks = shape.intermediate / 32;
    int codes = 0, words = 0, wrong_refs = 0, wides = 0;
    for (int r = 0; r < shape.hidden; ++r) {
        const std::uint8_t* band = record.data() + moe::mxfp4_up_bytes(shape) + static_cast<std::size_t>(r / 128) * blocks * 2176;
        int least = 255, most = 0;
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* unit = band + b * 2176;
            bool live = false;
            for (int k = 0; k < 32; ++k) {
                const int a = r % 128 / 16, i = r % 8; // line byte: 32 (a / 4) + 16 (i / 4) + 4 (a % 4) + i % 4
                const unsigned byte = unit[64 * k + 32 * (a / 4) + 16 * (i / 4) + 4 * (a % 4) + i % 4];
                const unsigned code = down.code(r, 32 * b + k);
                codes += (r % 16 < 8 ? byte & 15U : byte >> 4) != code;
                live = live || (code & 7U) != 0;
            }
            const int stored = down.scales[static_cast<std::size_t>(r) * blocks + b], word = unit[2048 + r % 128];
            if (live) {
                words += word != stored;
                least = std::min(least, stored);
                most  = std::max(most, stored);
            }
        }
        const bool wide = most - least > 26 && least <= most;
        wides += wide;
        int all_most = 0;
        for (int b = 0; b < blocks; ++b) { all_most = std::max<int>(all_most, band[b * 2176 + 2048 + r % 128]); }
        wrong_refs += wide ? refs[r] != tall::kWideRow : refs[r] > least || (least <= most && all_most - refs[r] > 26) || refs[r] == tall::kWideRow;
    }
    check(codes == 0 && words == 0, label + ": " + std::to_string(codes) + " codes and " + std::to_string(words) + " live scale words misplaced");
    check(wrong_refs == 0, label + ": " + std::to_string(wrong_refs) + " wrong row references");

    std::vector<std::vector<std::uint16_t>> want;
    for (const auto& column : h) { want.push_back(exact_rows(down, column)); }
    const int parts[] = {0, 48, 64,
                         blocks}; // whole runs, the first ending inside a piece of 32 blocks
    std::vector<tall::LiveUnits> live(moe::kMaxColumns);
    const auto lines = std::make_unique<tall::Codes>();
    std::vector<tall::BandSums> sums(3 * moe::kMaxColumns);
    int differ = 0;
    for (const moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        for (int n = 1; n <= static_cast<int>(h.size()); ++n) {
            const Encoded he = encode(h, n, true);
            std::memset(static_cast<void*>(live.data()), 0xA5,
                        sizeof(tall::LiveUnits) * live.size()); // a round before this one's
            for (int p = 0; p < 3; ++p) {
                for (int c = 0; c < n; ++c) {
                    tall::pack_live(isa, he.ptrs[c], parts[p], parts[p + 1], live[c]);
                }
            }
            std::vector<std::vector<std::uint16_t>> y(n, std::vector<std::uint16_t>(shape.hidden));
            std::vector<std::uint16_t*> yp;
            for (auto& v : y) { yp.push_back(v.data()); }
            for (int band = 0; band < shape.hidden / tall::kRows; ++band) {
                for (int p = 0; p < 3; ++p) {
                    tall::band_sums(isa, shape, record.data(), refs.data(), live.data(), n, band,
                                    parts[p], parts[p + 1],
                                    &sums[static_cast<std::size_t>(p) * moe::kMaxColumns], *lines);
                }
                tall::round_band(isa, shape, record.data(), refs.data(), he.ptrs.data(), he.emax.data(), n, band, sums.data(), 3, yp.data());
            }
            for (int c = 0; c < n; ++c) { differ += y[c] != want[c]; }
        }
    }
    check(differ == 0, label + ", tall form: " + std::to_string(differ) + " columns differ from the exact expert");
    std::printf("%s: tall form, %d wide rows\n", label.c_str(), wides);
}

// mxfp8_round against every E4M3 value: per 32 elements the smallest power-of-two scale under which no magnitude exceeds
// 448, then the nearest value, the even code on a tie.
void check_mxfp8_round(std::mt19937& rng) {
    std::vector<double> codes; // every finite magnitude, by code
    for (int c = 0; c < 127; ++c) {
        const int e = c >> 3, m = c & 7;
        codes.push_back(e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10));
    }
    const auto nearest = [&](double v) {
        std::size_t best = 0;
        for (std::size_t c = 1; c < codes.size(); ++c) {
            const double d = std::fabs(codes[c] - v), b = std::fabs(codes[best] - v);
            if (d < b || (d == b && c % 2 == 0)) { best = c; }
        }
        return best;
    };
    int bad = 0, ties = 0, small = 0;
    for (int g = 0; g < 3000; ++g) {
        std::uint16_t v[32], out[32];
        const int top = 20 + static_cast<int>(rng() % 220), spread = 1 + static_cast<int>(rng() % 20);
        for (auto& x : v) {
            x = static_cast<std::uint16_t>((rng() & 0x807FU) | static_cast<unsigned>(top - static_cast<int>(rng() % spread)) << 7);
            if (g % 3 == 0) { x &= 0xFFF8U; } // ties
            if (rng() % 16 == 0) { x &= 0x8000U; }
        }
        double peak = 0;
        for (const auto x : v) { peak = std::max(peak, std::fabs(bf16_value(x))); }
        int e = 1;
        while (peak / std::ldexp(1.0, e - 127) > 448.0) { ++e; }
        moe::mxfp8_round(v, 32, out);
        for (int k = 0; k < 32; ++k) {
            const double scale = std::ldexp(1.0, e - 127), x = std::fabs(bf16_value(v[k])) / scale;
            const double want  = codes[nearest(x)] * scale;
            small += x != 0 && x < 0x1p-6;
            for (std::size_t c = 1; c < codes.size(); ++c) { ties += x * 2 == codes[c] + codes[c - 1]; }
            bad += std::fabs(bf16_value(out[k])) != want || (out[k] & 0x8000U) != (v[k] & 0x8000U);
        }
    }
    check(bad == 0 && ties > 100 && small > 100, "MXFP8 rounding: " + std::to_string(bad) + " wrong of 96,000, " +
                                                     std::to_string(ties) + " ties, " + std::to_string(small) + " subnormal codes");
    std::uint16_t v[32]{}, out[32];
    v[3] = 0x7F80U;
    v[4] = 0x3F81U;
    moe::mxfp8_round(v, 32, out);
    check(std::equal(v, v + 32, out), "a group with Inf must pass unchanged");
}

void check_team(const std::vector<std::uint16_t>& relu2, std::mt19937& rng, bool a8, bool raised) {
    const moe::ExpertShape shape = moe::kMistral5Shape;
    const moe::CpuIsa isa        = moe::best_cpu_isa();
    std::vector<std::vector<std::uint8_t>> records;
    for (const int wide : {2, 32, 27}) {
        records.emplace_back(moe::mxfp4_record_bytes(shape));
        Plain up = random_matrix(shape.intermediate, shape.hidden, wide, rng);
        if (wide == 2) { align_rows(up, 7, rng); }
        pack(up, records.back().data());
        pack(random_matrix(shape.hidden, shape.intermediate, wide, rng), records.back().data() + moe::mxfp4_up_bytes(shape));
    }
    const int widths[] = {1, 3, 8, 2, 5, 1, 8, 3};
    constexpr int kJobs = 8;
    std::vector<std::vector<std::vector<std::uint16_t>>> xs(kJobs), want(kJobs);
    std::vector<moe::CpuExpertJob> jobs(kJobs);
    for (int j = 0; j < kJobs; ++j) {
        const int n           = widths[j];
        const auto& record    = records[static_cast<std::size_t>(j) % records.size()];
        xs[static_cast<std::size_t>(j)] = make_columns(shape.hidden, n, rng);
        // Jobs 6 and 7 read job 2's columns, from the last to the first, job 7 its last twice.
        const auto source = [&](int c) { return j == 6 ? 7 - c : c == 2 ? 7 : 7 - c; };
        if (j > 5) { for (int c = 0; c < n; ++c) { xs[static_cast<std::size_t>(j)][c] = xs[2][source(c)]; } }
        auto inputs = xs[static_cast<std::size_t>(j)];
        if (a8) { for (auto& v : inputs) { moe::mxfp8_round(v.data(), shape.hidden, v.data()); } }
        const Encoded x = encode(inputs, n, false);
        std::vector<std::vector<std::uint16_t>> h(n, std::vector<std::uint16_t>(shape.intermediate));
        std::vector<std::uint16_t*> hp;
        for (auto& v : h) { hp.push_back(v.data()); }
        moe::mxfp4_up(isa, shape, record.data(), x.ptrs.data(), x.narrow_ptrs.data(), nullptr,
                      x.emax.data(), n, 0, shape.intermediate / 16, relu2.data(), hp.data());
        if (a8) { for (auto& v : h) { moe::mxfp8_round(v.data(), shape.intermediate, v.data()); } }
        const Encoded he = encode(h, n, false);
        auto& y = want[static_cast<std::size_t>(j)];
        y.assign(n, std::vector<std::uint16_t>(shape.hidden));
        std::vector<std::uint16_t*> yp;
        for (auto& v : y) { yp.push_back(v.data()); }
        moe::mxfp4_down(isa, shape, record.data(), he.ptrs.data(), he.narrow_ptrs.data(), he.emax.data(), n, 0,
                        shape.hidden / 16, yp.data());
        jobs[static_cast<std::size_t>(j)].record = record.data();
        jobs[static_cast<std::size_t>(j)].ncols  = n;
        jobs[static_cast<std::size_t>(j)].a8     = a8;
        for (int c = 0; c < n; ++c) {
            jobs[static_cast<std::size_t>(j)].x[c] = j > 5 ? xs[2][source(c)].data() : xs[static_cast<std::size_t>(j)][c].data();
        }
    }
    std::vector<std::vector<std::uint8_t>> refs(records.size(), std::vector<std::uint8_t>(shape.hidden));
    if (raised) { // the kernels' bits above are the stored form's
        for (std::size_t r = 0; r < records.size(); ++r) { moe::tall::raise_down_matrix(shape, records[r].data(), refs[r].data()); }
        for (int j = 0; j < kJobs; ++j) { jobs[static_cast<std::size_t>(j)].refs = refs[static_cast<std::size_t>(j) % refs.size()].data(); }
    }
    for (const int workers : {1, 3, 16}) {
        moe::CpuExpertTeam::Options options;
        options.workers    = workers;
        options.isa        = isa;
        options.max_jobs   = kJobs;
        options.activation = moe::ExpertActivation::kA16;
        options.shape      = shape;
        options.mxfp4      = true;
        options.mxfp4_tall = raised;
        moe::CpuExpertTeam team(options);
        std::vector<std::vector<std::uint16_t>> out(static_cast<std::size_t>(kJobs) * moe::kMaxColumns,
                                                    std::vector<std::uint16_t>(shape.hidden, 0xFFFFU));
        for (int j = 0; j < kJobs; ++j) {
            for (int c = 0; c < widths[j]; ++c) { jobs[static_cast<std::size_t>(j)].y[c] = out[static_cast<std::size_t>(j) * moe::kMaxColumns + c].data(); }
        }
        team.run(std::span<const moe::CpuExpertJob>(jobs).subspan(5)); // another round first: its state must not stay
        for (auto& v : out) { std::fill(v.begin(), v.end(), std::uint16_t{0xFFFFU}); }
        team.run(jobs);
        const auto wrong = [&](int first, int last) {
            int bad = 0;
            for (int j = first; j < last; ++j) {
                for (int c = 0; c < widths[j]; ++c) {
                    bad += out[static_cast<std::size_t>(j) * moe::kMaxColumns + c] != want[static_cast<std::size_t>(j)][c];
                }
            }
            return bad;
        };
        const int bad = wrong(0, kJobs);
        check(bad == 0, "the team's MXFP4 round at " + std::to_string(workers) + " workers differs from the kernels in " +
                            std::to_string(bad) + " columns");
        // One job a round: with few columns several workers share a column's encoding (a NaN column among them).
        for (int j = 0; j < kJobs; ++j) {
            for (int repeat = 0; repeat < 20; ++repeat) {
                for (auto& v : out) { std::fill(v.begin(), v.end(), std::uint16_t{0xFFFFU}); }
                team.run(std::span<const moe::CpuExpertJob>(jobs).subspan(static_cast<std::size_t>(j), 1));
                const int alone = wrong(j, j + 1);
                check(alone == 0, "job " + std::to_string(j) + " alone at " + std::to_string(workers) + " workers differs in " +
                                      std::to_string(alone) + " columns");
            }
        }
    }
    std::printf("team: the MXFP4 round at 1, 3 and 16 workers gives the kernels' bits, whole and a job alone%s%s\n",
                a8 ? " on MXFP8 inputs" : "", raised ? ", down matrices in the tall form" : "");
}

void check_team(const std::vector<std::uint16_t>& relu2, std::mt19937& rng) {
    for (const bool a8 : {false, true}) {
        for (const bool raised : {false, true}) { check_team(relu2, rng, a8, raised); }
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
    // A team that was not set up for the tall form, and a round of both forms.
    std::vector<std::uint8_t> record(moe::mxfp4_record_bytes(moe::kMistral5Shape)), refs(768, 127);
    std::vector<std::uint16_t> x(768), y(768);
    moe::CpuExpertJob jobs[2];
    for (auto& job : jobs) {
        job.record = record.data();
        job.ncols  = 1;
        job.x[0]   = x.data();
        job.y[0]   = y.data();
    }
    jobs[0].refs = refs.data();
    for (const bool raised : {false, true}) {
        moe::CpuExpertTeam::Options options;
        options.activation = moe::ExpertActivation::kA16;
        options.shape      = moe::kMistral5Shape;
        options.mxfp4      = true;
        options.mxfp4_tall = raised;
        moe::CpuExpertTeam team(options);
        bool threw = false;
        try {
            team.run(std::span<const moe::CpuExpertJob>(jobs, raised ? 2 : 1));
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, raised ? "a round of jobs in both forms must be refused" : "a tall job of a team without them must be refused");
    }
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
        moe::mxfp4_up(moe::CpuIsa::kScalar, moe::kMistral5Shape, record.data(), x, xn, nullptr,
                      emax, 9, 0, 1, relu2.data(), hp);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "nine columns must be refused");
    refused = false;
    try {
        moe::mxfp4_up(moe::CpuIsa::kScalar, moe::kMistral5Shape, record.data(), x, xn, nullptr,
                      emax, 1, 256, 257, relu2.data(), hp);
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
        for (const int wide : {2, 26, 27, 32, 88}) {
            const Plain up   = random_matrix(shape.intermediate, shape.hidden, wide, rng);
            const Plain down = random_matrix(shape.hidden, shape.intermediate, wide, rng);
            check_expert(shape, up, down, "random expert, spread " + std::to_string(wide), relu2, rng, nullptr);
        }
        for (const int spread : {2, 3, 4}) { // three binades are the most a flat row group takes
            const Plain up =
                plain_rows(random_matrix(shape.intermediate, shape.hidden, 26, rng), spread, rng);
            const Plain down =
                plain_rows(random_matrix(shape.hidden, shape.intermediate, 26, rng), spread, rng);
            const int flat = flat_groups(up) + flat_groups(down);
            check(spread < 4 ? flat == 3 * (shape.intermediate + shape.hidden) / 64 : flat < 8,
                  "flat row groups of the plain expert: " + std::to_string(flat));
            check_expert(shape, up, down, "plain rows, spread " + std::to_string(spread), relu2,
                         rng, nullptr);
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
        check_mxfp8_round(rng);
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
