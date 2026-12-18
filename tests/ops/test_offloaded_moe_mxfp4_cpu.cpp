// The CPU route of MXFP4 expert banks (src/ops/offloaded_sparse_moe/cpu/mxfp4_expert.h; Mistral 5's routed experts,
// docs/maintainer/mistral5_nano-design.md §9.8). Host-only.
//
// Records are packed here from plain rows into mxfp4_expert_rg16_v1's units (this file's packer, not the converter's).
// Oracle: the scalar exact expert of ops/mxfp4/mxfp4_exact.h on the plain rows (infernix_mxfp4_exact_test qualifies it
// against a bignum): x encoded under its column exponent (canon::a16_value), the up rows rounded to BF16, the clamped
// ReLU², h encoded under its own exponent, the down rows. Every ISA this host runs, at every width 1-8, must return its
// bits for h and y: rows whose live scale words span 0-2, 26 and 27-32 binades (the vector ISAs' int64 and int128 rows),
// dead blocks with scale words 3 and 246, all-dead rows, columns whose blocks are narrow and wide, and a non-finite
// column (NaN outputs).
//
// INFERNIX_MXFP4_EXPERT_FIXTURE (optional): "UP;DOWN", one checkpoint expert's w1 and w2 as
// .local/nemochonk/scripts/expert_fixture.py writes them, e.g. layer 5's expert 74 (279 down rows above 26 binades).

#include "ops/op_family.h"
#include "ops/common/canonical_math.h"
#include "ops/mxfp4/mxfp4_exact.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace moe   = infernix::ops::offloaded_moe;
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

// The oracle's BF16 outputs of every row of `m` against one column.
std::vector<std::uint16_t> oracle_rows(const Plain& m, const std::vector<std::uint16_t>& v) {
    int emax           = 0;
    const auto x       = canonical_x(v, emax);
    const int blocks   = m.k / 32;
    std::vector<std::uint16_t> y(m.rows);
    for (int r = 0; r < m.rows; ++r) {
        const std::uint8_t* c = &m.codes[static_cast<std::size_t>(r) * m.k / 2];
        const std::uint8_t* s = &m.scales[static_cast<std::size_t>(r) * blocks];
        const int e           = mx::ref_exponent(c, s, blocks);
        y[r]                  = mx::output_bf16(mx::row_dot(c, s, x.data(), m.k, e), e, emax);
    }
    return y;
}

// Columns: N(0, 1) (mostly narrow blocks), a 40-binade range (wide blocks), and one with a NaN.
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

// The whole expert on `isa` at widths 1..8 against the oracle (h and y bits).
void check_expert(const moe::ExpertShape& shape, const Plain& up, const Plain& down, const std::string& label,
                  std::mt19937& rng) {
    constexpr float kClamp = 16.0F;
    std::vector<std::uint8_t> record(moe::mxfp4_record_bytes(shape));
    pack(up, record.data());
    pack(down, record.data() + moe::mxfp4_up_bytes(shape));
    const auto xs = make_columns(shape.hidden, moe::kMaxColumns, rng);
    // The oracle per column: h then y.
    std::vector<std::vector<std::uint16_t>> h_ref(moe::kMaxColumns), y_ref(moe::kMaxColumns);
    for (int c = 0; c < moe::kMaxColumns; ++c) {
        h_ref[c] = oracle_rows(up, xs[c]);
        for (auto& v : h_ref[c]) { v = mx::expert_relu2_bf16(v, kClamp); }
        y_ref[c] = oracle_rows(down, h_ref[c]);
    }
    int isas = 0;
    for (const moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        ++isas;
        for (int n = 1; n <= moe::kMaxColumns; ++n) {
            const Encoded x = encode(xs, n);
            std::vector<std::vector<std::uint16_t>> h(n, std::vector<std::uint16_t>(shape.intermediate));
            std::vector<std::uint16_t*> hp;
            for (auto& v : h) { hp.push_back(v.data()); }
            moe::mxfp4_up(isa, shape, record.data(), x.ptrs.data(), x.narrow_ptrs.data(), x.emax.data(), n, 0,
                          shape.intermediate / 16, kClamp, hp.data());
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
                    std::snprintf(what, sizeof what, "%s, %s, width %d, column %d: %d h and %d y values differ from the oracle",
                                  label.c_str(), moe::cpu_isa_name(isa), n, c, bad_h, bad_y);
                    check(false, what);
                }
            }
        }
    }
    std::printf("%s: %d ISAs x widths 1-8 checked against the exact expert\n", label.c_str(), isas);
}

bool read_fixture(const std::string& path, Plain& m) {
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

void check_refusals() {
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
        moe::mxfp4_up(moe::CpuIsa::kScalar, moe::kMistral5Shape, record.data(), x, xn, emax, 9, 0, 1, 16.0F, hp);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "nine columns must be refused");
    refused = false;
    try {
        moe::mxfp4_up(moe::CpuIsa::kScalar, moe::kMistral5Shape, record.data(), x, xn, emax, 1, 256, 257, 16.0F, hp);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "up rows beyond the intermediate size must be refused");
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_mxfp4_cpu) {
    try {
        std::mt19937 rng(20261218);
        const moe::ExpertShape shape = moe::kMistral5Shape;
        for (const int wide : {2, 26, 27, 32}) {
            const Plain up   = random_matrix(shape.intermediate, shape.hidden, wide, rng);
            const Plain down = random_matrix(shape.hidden, shape.intermediate, wide, rng);
            check_expert(shape, up, down, "random expert, spread " + std::to_string(wide), rng);
        }
        if (const char* list = std::getenv("INFERNIX_MXFP4_EXPERT_FIXTURE"); list != nullptr && *list != '\0') {
            const std::string s(list);
            const auto split = s.find(';');
            Plain up, down;
            if (split == std::string::npos || !read_fixture(s.substr(0, split), up) || !read_fixture(s.substr(split + 1), down) ||
                up.rows != shape.intermediate || up.k != shape.hidden || down.rows != shape.hidden || down.k != shape.intermediate) {
                check(false, "INFERNIX_MXFP4_EXPERT_FIXTURE: expected \"UP;DOWN\" fixtures of Mistral 5's geometry");
            } else {
                check_expert(shape, up, down, "checkpoint expert " + s, rng);
            }
        }
        check_refusals();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d MXFP4 CPU expert checks failed\n", g_failures);
        return 1;
    }
    std::printf("MXFP4 CPU experts: every ISA and width bit-equal to the exact expert\n");
    return 0;
}
