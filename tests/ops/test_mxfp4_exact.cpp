// The exact MXFP4 W4A16 arithmetic and the routed experts' clamped ReLU² (src/ops/mxfp4/mxfp4_exact.h;
// docs/maintainer/mistral5_nano-design.md §9.8) against independent oracles. Host-only.
//
// - Rows: every output's binary32 and BF16 bits against a bignum sum of table-decoded E2M1 values times the encoded
//   column, each term placed relative to the smallest scale word of all the row's blocks (not the header's live-block
//   reference), at K = 768 and 4,096 with live spreads 0, 26, 27, 32, 62, 63 and 90. Rows include two top blocks
//   that cancel exactly (their 2^spread terms pass through int128), dead blocks with extreme scale words (3, 246),
//   all-dead rows; columns include N(0, 1), a range wider than A16's 13 exact binades, all zeros and a non-finite one.
// - INFERNIX_MXFP4_MATRIX_FIXTURE (optional; paths separated by ';'): real checkpoint matrices, the up.bin and down.bin
//   `python -m tools.mistral5.expert_fixture` writes (int32 rows, int32 k, the codes [rows, k / 2], the scale words
//   [rows, k / 32]), e.g. layer 5's expert 74, whose 768 down rows span 24-32 binades; every row at the N(0, 1),
//   wide-range and non-finite columns.
// - The clamped ReLU² for all 65,536 BF16 inputs: NaN, the infinities, zeros and negatives exactly; for each positive
//   finite input, h = bf16_rn(c^2) for a BF16 c bracketing 16 tanh(u / 16) in binary64, and h non-decreasing in u.
//   The inputs where the canonical tanh gives another h than a correctly rounded clamp would are counted (printed).

#include "ops/op_family.h"
#include "ops/common/canonical_math.h"
#include "ops/mxfp4/mxfp4_exact.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace canon = infernix::ops::canon;
namespace mx    = infernix::mxfp4;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// ---------------------------------------------------------------------------- the bignum oracle

// sum of limb[i] * 2^(32 i); normalized, every limb but the top one is in [0, 2^32).
struct Big {
    static constexpr int kLimbs = 12; // 384 bits: terms below 2^25 * 2^243
    std::int64_t limb[kLimbs] = {};

    void normalize() {
        for (int i = 0; i + 1 < kLimbs; ++i) {
            const std::int64_t carry = limb[i] >> 32; // floor
            limb[i] -= carry * (std::int64_t{1} << 32);
            limb[i + 1] += carry;
        }
    }
    // += term * 2^shift (|term| < 2^25, shift >= 0).
    void add(std::int64_t term, int shift) {
        limb[shift / 32] += term * (std::int64_t{1} << (shift % 32));
        normalize();
    }
    // The binary32 nearest value * 2^k, ties to even; `normal` receives whether the result is 0 or a finite normal
    // value (the oracle covers only those).
    float to_float(int k, bool& normal) const {
        Big m = *this;
        const bool negative = m.limb[kLimbs - 1] < 0;
        if (negative) {
            for (auto& l : m.limb) { l = -l; }
            m.normalize();
        }
        auto bit = [&](int i) { return static_cast<int>((m.limb[i / 32] >> (i % 32)) & 1); };
        int msb = 32 * kLimbs - 1;
        while (msb >= 0 && bit(msb) == 0) { --msb; }
        normal = true;
        if (msb < 0) { return 0.0F; }
        const int lsb = msb > 23 ? msb - 23 : 0;
        double mant = 0;
        for (int i = msb; i >= lsb; --i) { mant = 2 * mant + bit(i); }
        if (lsb > 0) {
            const bool half = bit(lsb - 1) != 0;
            bool sticky     = false;
            for (int i = 0; i < lsb - 1; ++i) { sticky = sticky || bit(i) != 0; }
            if (half && (sticky || std::fmod(mant, 2.0) != 0.0)) { mant += 1; }
        }
        const double value = std::ldexp(mant, lsb + k);
        normal             = value >= 0x1p-126 && value <= 3.4028234663852886e38;
        return static_cast<float>(negative ? -value : value);
    }
};

// The doubled E2M1 value by its table (not canon::e2m1_x2's bit form).
std::int64_t decoded_x2(unsigned code) {
    static const double kValue[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const auto v = static_cast<std::int64_t>(2.0 * kValue[code & 7U]);
    return (code & 8U) != 0 ? -v : v;
}

// The oracle's binary32 output of one row against one encoded column (emax finite).
float oracle_row(const std::uint8_t* codes, const std::uint8_t* scales, const std::int32_t* x, int k, int emax,
                 bool& normal) {
    int lowest = 255;
    for (int b = 0; b < k / 32; ++b) { lowest = scales[b] < lowest ? scales[b] : lowest; }
    Big sum;
    for (int j = 0; j < k; ++j) {
        const unsigned code = (codes[j / 2] >> (4 * (j % 2))) & 0x0FU;
        sum.add(decoded_x2(code) * x[j], scales[j / 32] - lowest);
    }
    return sum.to_float(lowest + emax - 275, normal);
}

// ---------------------------------------------------------------------------- rows

struct Column {
    std::vector<std::uint16_t> v;
    std::vector<std::int32_t> x;
    int emax = 0;
    std::string name;
};

Column encode(std::vector<std::uint16_t> v, std::string name) {
    Column c;
    c.emax = canon::a16_column_exponent(v.data(), static_cast<int>(v.size()));
    c.x.resize(v.size());
    for (std::size_t j = 0; j < v.size(); ++j) {
        c.x[j] = c.emax == canon::kA16NonFinite ? 0 : canon::a16_value(v[j], c.emax);
    }
    c.v    = std::move(v);
    c.name = std::move(name);
    return c;
}

// N(0, 1), a 40-binade range, zeros and one +inf; every one copies block 0's values into block 1 (the cancelling rows'
// two top blocks).
std::vector<Column> columns(int k, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::uniform_real_distribution<float> e(-30.0F, 10.0F);
    std::vector<std::uint16_t> normal(k), wide(k), zeros(k, 0), inf(k);
    for (int j = 0; j < k; ++j) {
        normal[j] = canon::f32_to_bf16_rn(n(rng));
        wide[j]   = canon::f32_to_bf16_rn(std::ldexp(rng() % 2 ? -1.0F : 1.0F, static_cast<int>(e(rng))) * (1.0F + n(rng) / 8));
        inf[j]    = canon::f32_to_bf16_rn(n(rng));
    }
    inf[k / 3] = 0x7F80U;
    for (auto* v : {&normal, &wide, &inf}) {
        for (int j = 0; j < 32; ++j) { (*v)[32 + j] = (*v)[j]; }
    }
    return {encode(normal, "N(0,1)"), encode(wide, "40 binades"), encode(zeros, "zeros"), encode(inf, "+inf")};
}

// A row of k elements whose live blocks span `spread` binades: blocks 0 and 1 at top = base + spread, block 2 at base,
// the rest in [base, base + min(spread, 4)]. `kind` 1: block 1 is block 0 negated (the top terms cancel); 2: a few dead
// blocks with scale words 3 and 246; 3: every block dead.
void make_row(int k, int spread, int kind, std::mt19937& rng, std::uint8_t* codes, std::uint8_t* scales) {
    const int blocks = k / 32, top = 120, base = top - spread;
    for (int i = 0; i < k / 2; ++i) { codes[i] = static_cast<std::uint8_t>(rng()); }
    for (int b = 0; b < blocks; ++b) { scales[b] = static_cast<std::uint8_t>(base + rng() % (1 + (spread < 4 ? spread : 4))); }
    scales[0] = scales[1] = static_cast<std::uint8_t>(top);
    scales[2]             = static_cast<std::uint8_t>(base);
    codes[2 * 16] |= 0x01; // block 2 live
    codes[0] |= 0x01;      // block 0 live
    if (kind == 1) {
        for (int i = 0; i < 16; ++i) { codes[16 + i] = codes[i] ^ 0x88U; }
    } else if (kind == 2) {
        for (int b = 3; b < blocks; b += 5) {
            std::memset(codes + 16 * b, b % 2 ? 0x88 : 0x00, 16);
            scales[b] = static_cast<std::uint8_t>(b % 3 ? 3 : 246);
        }
    } else if (kind == 3) {
        for (int i = 0; i < k / 2; ++i) { codes[i] &= 0x88U; }
    }
}

// One row against every column: the header's binary32 and BF16 bits against the oracle's.
void check_row(const std::uint8_t* codes, const std::uint8_t* scales, int k, const std::vector<Column>& cols,
               const std::string& label, int& checked, int& outside) {
    const int e_ref = mx::ref_exponent(codes, scales, k / 32);
    for (const Column& c : cols) {
        const mx::I128 r     = mx::row_dot(codes, scales, c.x.data(), k, e_ref);
        const float got      = mx::output_f32(r, e_ref, c.emax);
        const std::uint16_t h = mx::output_bf16(r, e_ref, c.emax);
        float want           = 0;
        std::uint16_t want_h = 0;
        if (c.emax == canon::kA16NonFinite) {
            want   = canon::f32_from_bits(canon::kCanonicalNan);
            want_h = 0x7FC0U;
        } else {
            bool normal = true;
            want        = oracle_row(codes, scales, c.x.data(), k, c.emax, normal);
            want_h      = canon::f32_to_bf16_rn(want);
            if (!normal) {
                ++outside;
                continue;
            }
        }
        ++checked;
        if (std::memcmp(&got, &want, 4) != 0 || h != want_h) {
            char what[256];
            std::snprintf(what, sizeof what, "%s, column %s: %a (bf16 %04x), oracle %a (bf16 %04x)", label.c_str(),
                          c.name.c_str(), static_cast<double>(got), h, static_cast<double>(want), want_h);
            check(false, what);
        }
    }
}

void check_synthetic(std::mt19937& rng) {
    int checked = 0, outside = 0;
    for (const int k : {768, 4096}) {
        const auto cols = columns(k, rng);
        std::vector<std::uint8_t> codes(k / 2), scales(k / 32);
        for (const int spread : {0, 26, 27, 32, 62, 63, 90}) {
            for (int kind = 0; kind < 4; ++kind) {
                for (int rep = 0; rep < 6; ++rep) {
                    make_row(k, spread, kind, rng, codes.data(), scales.data());
                    char label[96];
                    std::snprintf(label, sizeof label, "K %d, spread %d, kind %d, row %d", k, spread, kind, rep);
                    check_row(codes.data(), scales.data(), k, cols, label, checked, outside);
                }
            }
        }
    }
    check(outside == 0, "a synthetic output left the oracle's normal range");
    std::printf("synthetic rows: %d outputs checked against the bignum oracle\n", checked);
}

// The live spread of a row's scale words (the converter's row_exponent_spread).
int live_spread(const std::uint8_t* codes, const std::uint8_t* scales, int blocks) {
    int lo = 255, hi = 0;
    for (int b = 0; b < blocks; ++b) {
        if (!mx::live_block(codes + 16 * b)) { continue; }
        lo = scales[b] < lo ? scales[b] : lo;
        hi = scales[b] > hi ? scales[b] : hi;
    }
    return hi >= lo ? hi - lo : 0;
}

void check_fixture(const std::string& path, std::mt19937& rng) {
    std::ifstream in(path, std::ios::binary);
    std::int32_t rows = 0, k = 0;
    in.read(reinterpret_cast<char*>(&rows), 4);
    in.read(reinterpret_cast<char*>(&k), 4);
    if (!in || rows <= 0 || k <= 0 || k % 32 != 0 || k > 32 * mx::kMaxBlocks) {
        check(false, path + ": not a fixture (rows, k, codes, scale words)");
        return;
    }
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * k / 2), scales(static_cast<std::size_t>(rows) * k / 32);
    in.read(reinterpret_cast<char*>(codes.data()), static_cast<std::streamsize>(codes.size()));
    in.read(reinterpret_cast<char*>(scales.data()), static_cast<std::streamsize>(scales.size()));
    if (!in) {
        check(false, path + ": truncated");
        return;
    }
    auto cols = columns(k, rng);
    cols.erase(cols.begin() + 2); // zeros: covered by the synthetic rows
    int checked = 0, outside = 0, wide = 0, widest = 0;
    for (int r = 0; r < rows; ++r) {
        const std::uint8_t* c = codes.data() + static_cast<std::size_t>(r) * k / 2;
        const std::uint8_t* s = scales.data() + static_cast<std::size_t>(r) * k / 32;
        const int spread      = live_spread(c, s, k / 32);
        wide += spread > 26;
        widest = spread > widest ? spread : widest;
        check_row(c, s, k, cols, path + " row " + std::to_string(r), checked, outside);
    }
    check(outside == 0, path + ": an output left the oracle's normal range");
    std::printf("%s: %d rows x K %d, live spreads up to %d (%d rows above 26): %d outputs checked against the oracle\n",
                path.c_str(), rows, k, widest, wide, checked);
}

// ---------------------------------------------------------------------------- the clamped ReLU²

double bf16_value(std::uint16_t b) { return static_cast<double>(canon::bf16_to_f32(b)); }

// The BF16 neighbours lo <= t <= hi of a positive t <= 16.
void bracket(double t, std::uint16_t& lo, std::uint16_t& hi) {
    std::uint16_t b = static_cast<std::uint16_t>(canon::f32_bits(static_cast<float>(t)) >> 16);
    while (b > 0 && bf16_value(b) > t) { --b; }
    while (bf16_value(static_cast<std::uint16_t>(b + 1)) <= t) { ++b; }
    lo = b;
    hi = bf16_value(b) == t ? b : static_cast<std::uint16_t>(b + 1);
}

std::uint16_t bf16_square(std::uint16_t c) {
    const float v = canon::bf16_to_f32(c);
    return canon::f32_to_bf16_rn(v * v); // exact in binary32
}

void check_relu2() {
    constexpr float kCap = 16.0F;
    int not_bracketed = 0, special = 0, unlike_cr = 0, decreasing = 0;
    std::uint16_t previous = 0;
    for (unsigned u = 0; u < 65536; ++u) {
        const auto in  = static_cast<std::uint16_t>(u);
        const auto h   = mx::expert_relu2_bf16(in, kCap);
        const bool nan = (in & 0x7FFFU) > 0x7F80U;
        if (nan) {
            special += h != 0x7FC0U;
            continue;
        }
        if (in == 0x7F80U) {
            special += h != 0x4380U; // 256
            continue;
        }
        if ((in & 0x8000U) != 0 || in == 0) {
            special += h != 0;
            continue;
        }
        const double t = 16.0 * std::tanh(bf16_value(in) / 16.0);
        std::uint16_t lo = 0, hi = 0;
        bracket(t, lo, hi);
        not_bracketed += h != bf16_square(lo) && h != bf16_square(hi);
        // A correctly rounded clamp: t's nearest BF16 (binary64 t is far closer than half a BF16 ulp unless a tie).
        const std::uint16_t cr = t - bf16_value(lo) < bf16_value(hi) - t ? lo : t - bf16_value(lo) > bf16_value(hi) - t ? hi
                                 : ((lo & 1U) == 0 ? lo : hi);
        unlike_cr += h != bf16_square(cr);
        decreasing += u > 1 && h < previous; // positive BF16 bits order as their values; h is positive
        previous = h;
    }
    check(special == 0, "the clamped ReLU² of NaN, an infinity, a zero or a negative input");
    check(not_bracketed == 0, "a clamped ReLU² whose clamp does not bracket 16 tanh(u / 16)");
    check(decreasing == 0, "the clamped ReLU² decreases between positive inputs");
    std::printf("clamped ReLU2: 65,536 inputs; %d positive inputs give another h than a correctly rounded clamp\n",
                unlike_cr);
}

} // namespace

INFERNIX_OP_TEST(mxfp4_exact) {
    std::mt19937 rng(20261218);
    check_synthetic(rng);
    if (const char* list = std::getenv("INFERNIX_MXFP4_MATRIX_FIXTURE"); list != nullptr && *list != '\0') {
        std::stringstream paths(list);
        for (std::string path; std::getline(paths, path, ';');) {
            if (!path.empty()) { check_fixture(path, rng); }
        }
    }
    check_relu2();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d MXFP4 exact checks failed\n", g_failures);
        return 1;
    }
    std::printf("MXFP4 exact arithmetic: every output bit-equal to the bignum oracle\n");
    return 0;
}
