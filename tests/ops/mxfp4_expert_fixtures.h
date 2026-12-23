#pragma once

// MXFP4 expert records for the Mistral 5 expert tests (test_offloaded_moe_mxfp4_cpu.cpp, test_offloaded_moe_mxfp4.cu):
// matrices as plain rows, this file's own packer into mxfp4_expert_rg16_v1's units (not the converter's), random rows
// with chosen scale-word spreads, the checkpoint fixtures of `python -m tools.mistral5.expert_fixture`, and the
// oracle: the exact expert by ops/mxfp4/mxfp4_exact.h's scalar arithmetic on the plain rows.

#include "ops/common/canonical_math.h"
#include "ops/mxfp4/mxfp4_exact.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace infernix::test::mxfp4_fixtures {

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
inline void pack(const Plain& m, std::uint8_t* out) {
    const int blocks = m.k / 32;
    for (int g = 0; g < m.rows / 16; ++g) {
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* unit = out + (static_cast<std::size_t>(g) * blocks + b) * ops::offloaded_moe::kMxfp4UnitBytes;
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

// A whole record of `shape` from its up and down matrices.
inline std::vector<std::uint8_t> pack_record(const ops::offloaded_moe::ExpertShape& shape, const Plain& up, const Plain& down) {
    std::vector<std::uint8_t> record(ops::offloaded_moe::mxfp4_record_bytes(shape));
    pack(up, record.data());
    pack(down, record.data() + ops::offloaded_moe::mxfp4_up_bytes(shape));
    return record;
}

// Random rows; every eighth row's live words span `wide` binades (block 0 at the top), every ninth has dead blocks with
// words 3 and 246, every 37th is all dead.
inline Plain random_matrix(int rows, int k, int wide, std::mt19937& rng) {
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

// The sign that aligned columns and rows share at element j (true: negative).
inline bool shared_sign(int j) { return ((static_cast<std::uint32_t>(j) * 2654435761U) >> 16 & 1U) != 0; }

// Turns one row in `every` of an up matrix along the shared signs and the others against them: a column that has them
// leaves about one hidden unit in `every` live. The routed experts leave one in seven.
inline void align_rows(Plain& up, int every, std::mt19937& rng) {
    for (int r = 0; r < up.rows; ++r) {
        const bool along = rng() % static_cast<unsigned>(every) == 0;
        for (int j = 0; j < up.k; ++j) {
            const auto bit = static_cast<std::uint8_t>(j % 2 == 0 ? 0x08U : 0x80U);
            auto& codes    = up.codes[static_cast<std::size_t>(r) * up.k / 2 + j / 2];
            codes          = static_cast<std::uint8_t>(shared_sign(j) == along ? codes | bit : codes & ~bit);
        }
    }
}

// One matrix of a checkpoint fixture (up.bin, down.bin): int32 rows, int32 k, the codes, the scale words.
inline bool read_plain(const std::string& path, Plain& m) {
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

inline std::vector<std::uint8_t> read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// ---------------------------------------------------------------------------- the exact expert (the oracle)

// A BF16 column's A16 integers (canon::a16_value) and exponent.
inline std::vector<std::int32_t> canonical_x(const std::vector<std::uint16_t>& v, int& emax) {
    emax = ops::canon::a16_column_exponent(v.data(), static_cast<int>(v.size()));
    std::vector<std::int32_t> x(v.size(), 0);
    if (emax != ops::canon::kA16NonFinite) {
        for (std::size_t j = 0; j < v.size(); ++j) { x[j] = ops::canon::a16_value(v[j], emax); }
    }
    return x;
}

// The exact route's BF16 outputs of every row of `m` against one column (before any activation), by the scalar
// arithmetic of ops/mxfp4/mxfp4_exact.h on the plain rows.
inline std::vector<std::uint16_t> exact_rows(const Plain& m, const std::vector<std::uint16_t>& v) {
    int emax         = 0;
    const auto x     = canonical_x(v, emax);
    const int blocks = m.k / 32;
    std::vector<std::uint16_t> y(m.rows);
    for (int r = 0; r < m.rows; ++r) {
        const std::uint8_t* c = &m.codes[static_cast<std::size_t>(r) * m.k / 2];
        const std::uint8_t* s = &m.scales[static_cast<std::size_t>(r) * blocks];
        const int e           = mxfp4::ref_exponent(c, s, blocks);
        y[r]                  = mxfp4::output_bf16(mxfp4::row_dot(c, s, x.data(), m.k, e), e, emax);
    }
    return y;
}

// The exact expert of one column: the up rows, the clamped ReLU² (`relu2`, mxfp4_relu2_table), the down rows.
inline std::vector<std::uint16_t> exact_expert(const Plain& up, const Plain& down, const std::vector<std::uint16_t>& x,
                                               const std::vector<std::uint16_t>& relu2) {
    std::vector<std::uint16_t> h = exact_rows(up, x);
    for (auto& v : h) { v = relu2[v]; }
    return exact_rows(down, h);
}

} // namespace infernix::test::mxfp4_fixtures
