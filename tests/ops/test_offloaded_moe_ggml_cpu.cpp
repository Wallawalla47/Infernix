// The CPU route for GGUF (ggml) and block-FP8 expert banks (src/ops/offloaded_sparse_moe/cpu/ggml_expert.h,
// fp8_expert.h;
// docs/maintainer/qwen3_8-flash-next-design.md §16.2.2, §19.3.25). Host-only.
//
// Records are random ggml blocks (finite binary16 scales) of every expert format pair. Oracle: the
// exact expert of ops/ggml/ggml_exact.h on A16 integers (whose decode, sums and rounding
// infernix_ggml_linear_test qualifies against an independent bignum oracle): x and h encoded under
// their column exponents, gate/up rows rounded to BF16, SwiGLU, the down rows. Every ISA this host
// runs, at every width 1-8, must return its bits, including columns of a wide dynamic range and a
// non-finite column (NaN outputs).

#include "ops/op_family.h"
#include "core/ggml_format.h"
#include "ops/common/canonical_math.h"
#include "ops/fp8_block/fp8_exact.h"
#include "ops/ggml/ggml_exact.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/cpu/ggml_expert.h"

#include "ggml_block_oracle.h"
#include "ggml_expert_records.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe   = infernix::ops::offloaded_moe;
namespace ggml  = infernix::ggml;
namespace canon = infernix::ops::canon;
using infernix::QType;

namespace {

int g_failures = 0;
std::string g_only_isa; // --isa: only this ISA's kernels (an emulated run)

using infernix::test::ggml_expert::bf16;
using infernix::test::ggml_expert::encode;
using infernix::test::ggml_expert::format_of;
using infernix::test::ggml_expert::oracle;
using infernix::test::ggml_expert::random_fp8_record;
using infernix::test::ggml_expert::random_rows;
using infernix::test::ggml_expert::row_bytes;
using infernix::test::ggml_expert::row_dot;
using infernix::test::ggml_expert::fp8_gate_tiles;

// Every pair at Flash-Next's geometry; block-FP8 also at Qwen4-35B-A3B's (2048/512), the other geometry
// whose FP8 banks the CPU serves.
void run(QType gu, QType down, std::mt19937& rng, const moe::ExpertShape& g = moe::kFlashNextShape) {
    const int H = g.hidden, I = g.intermediate;
    const bool fp8 = gu == QType::FP8_E4M3FN_B128;
    const moe::GgmlExpertFormat f = format_of(gu, down, g);
    if (!moe::ggml_cpu_supported(f, g)) {
        std::fprintf(stderr, "FAIL: pair (%d, %d) at %dx%d is not supported\n", static_cast<int>(gu), static_cast<int>(down), H, I);
        ++g_failures;
        return;
    }
    std::vector<std::uint8_t> record(2ULL * I * f.gate_row_bytes + static_cast<std::size_t>(H) * f.down_row_bytes +
                                     (fp8 ? 3ULL * fp8_gate_tiles(g) * 2 : 0));
    if (fp8) {
        random_fp8_record(g, rng, record.data());
    } else {
        random_rows(gu, 2 * I, H, rng, record.data());
        random_rows(down, H, I, rng, record.data() + 2ULL * I * f.gate_row_bytes);
    }
    // Eight columns: normal values, then a wide dynamic range with zeros, then one with an infinity.
    std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * moe::kMaxColumns);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> exponent(-40.0F, 12.0F);
    for (int c = 0; c < moe::kMaxColumns; ++c) {
        for (int j = 0; j < H; ++j) {
            float v = normal(rng);
            if (c == 5) { v = j % 17 == 0 ? 0.0F : std::ldexp(1.0F, static_cast<int>(exponent(rng))) * (j % 2 ? -1.0F : 1.0F); }
            x[static_cast<std::size_t>(c) * H + j] = bf16(v);
        }
    }
    x[static_cast<std::size_t>(7) * H + 123] = 0x7F80; // +inf: column 7's outputs are NaN
    std::vector<std::vector<std::uint16_t>> expected;
    for (int c = 0; c < moe::kMaxColumns; ++c) { expected.push_back(oracle(g, record.data(), f, x.data() + static_cast<std::size_t>(c) * H)); }
    const moe::CpuIsa isas[] = {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni};
    for (const auto isa : isas) {
        if (!moe::cpu_isa_supported(isa) || (!g_only_isa.empty() && g_only_isa != moe::cpu_isa_name(isa))) { continue; }
        // The 256-bit ISAs' tiled rows have a kernel per width 1-8; the other ISAs and FP8 take fewer.
        const bool tiled = !fp8 && (isa == moe::CpuIsa::kAvx2 || isa == moe::CpuIsa::kAvxVnni);
        for (const int ncols : tiled ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8} : std::vector<int>{1, 2, 3, 5, 8}) {
            // Columns are taken from the end for the narrow widths, so the special columns are covered.
            const int first = moe::kMaxColumns - ncols;
            std::vector<std::uint16_t> y(static_cast<std::size_t>(H) * ncols, 0xFFFF);
            const std::uint16_t* xp[moe::kMaxColumns];
            std::uint16_t* yp[moe::kMaxColumns];
            for (int c = 0; c < ncols; ++c) {
                xp[c] = x.data() + static_cast<std::size_t>(first + c) * H;
                yp[c] = y.data() + static_cast<std::size_t>(c) * H;
            }
            moe::ggml_expert_forward(isa, g, record.data(), f, ncols, xp, yp);
            std::size_t bad = 0;
            for (int c = 0; c < ncols; ++c) {
                for (int r = 0; r < H; ++r) {
                    bad += y[static_cast<std::size_t>(c) * H + r] != expected[static_cast<std::size_t>(first + c)][static_cast<std::size_t>(r)];
                }
            }
            if (bad != 0) {
                std::fprintf(stderr, "FAIL: pair (%d, %d) at %dx%d, %s, %d columns: %zu of %d outputs differ\n", static_cast<int>(gu),
                             static_cast<int>(down), H, I, moe::cpu_isa_name(isa), ncols, bad, H * ncols);
                ++g_failures;
            }
        }
    }
    // One thread, one column, the best ISA: the single-thread rate (information only; not under --isa,
    // which serves emulated runs).
    if (!g_only_isa.empty()) { return; }
    const moe::CpuIsa best = moe::best_cpu_isa();
    const std::uint16_t* xp[1] = {x.data()};
    std::vector<std::uint16_t> y(static_cast<std::size_t>(H));
    std::uint16_t* yp[1] = {y.data()};
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kRepeats = 20;
    for (int i = 0; i < kRepeats; ++i) { moe::ggml_expert_forward(best, g, record.data(), f, 1, xp, yp); }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRepeats;
    std::printf("pair (%d, %d) at %dx%d: %.0f us per expert on one %s thread (%.2f GB/s)\n", static_cast<int>(gu),
                static_cast<int>(down), H, I, us, moe::cpu_isa_name(best), static_cast<double>(record.size()) / us / 1e3);
}

// The geometries a format's CPU route refuses: GGUF banks serve Flash-Next's geometry only, block-FP8
// banks Flash-Next's and Qwen4-35B-A3B's, with row bytes of that geometry; the worker team and the miss
// service take a GGUF/FP8 bank at the same geometries.
void check_refusals() {
    const auto expect = [](bool got, bool want, const char* what) {
        if (got != want) {
            std::fprintf(stderr, "FAIL: %s %s\n", what, want ? "is refused" : "is accepted");
            ++g_failures;
        }
    };
    const QType fp8 = QType::FP8_E4M3FN_B128;
    expect(moe::ggml_cpu_supported(format_of(QType::GGML_IQ2_S, QType::GGML_IQ4_NL, moe::kQwen4_35BShape), moe::kQwen4_35BShape),
           false, "a GGUF pair at Qwen4-35B-A3B's geometry");
    expect(moe::ggml_cpu_supported(format_of(fp8, fp8, moe::kQwen3_5_122BShape), moe::kQwen3_5_122BShape), false,
           "block-FP8 at Qwen3.5-122B's geometry");
    expect(moe::ggml_cpu_supported(format_of(fp8, fp8, moe::kFlashNextShape), moe::kQwen4_35BShape), false,
           "block-FP8 at Qwen4-35B-A3B's geometry with Flash-Next's row bytes");
    expect(moe::ggml_cpu_supported(format_of(fp8, fp8, moe::kQwen4_35BShape), moe::kQwen4_35BShape), true,
           "block-FP8 at Qwen4-35B-A3B's geometry");
    const auto team_accepts = [](const moe::ExpertShape& g) {
        try {
            moe::CpuExpertTeam team({.workers = 2, .max_jobs = 2, .activation = moe::ExpertActivation::kA16, .ggml = true, .shape = g});
            return true;
        } catch (const std::exception&) { return false; }
    };
    expect(team_accepts(moe::kQwen4_35BShape), true, "a GGUF/FP8 worker team at Qwen4-35B-A3B's geometry");
    expect(team_accepts(moe::kQwen3_5_122BShape), false, "a GGUF/FP8 worker team at Qwen3.5-122B's geometry");
}

// The worker team's GGUF route (CpuExpertTeam::work_ggml, no barriers between the phases) against
// ggml_expert_forward: three jobs of one, two and three columns at 1, 3 and 16 workers, spinning or
// parking between rounds, three rounds each (later rounds reuse the per-job countdowns).
void check_team_ggml(std::mt19937& rng) {
    const int H = moe::kHidden, I = moe::kIntermediate;
    const QType gu = QType::GGML_IQ2_S, down = QType::GGML_IQ4_NL;
    const moe::GgmlExpertFormat f{.gate_up = gu, .down = down, .gate_row_bytes = row_bytes(gu, H), .down_row_bytes = row_bytes(down, I)};
    const std::size_t record = 2ULL * I * f.gate_row_bytes + static_cast<std::size_t>(H) * f.down_row_bytes;
    constexpr int kJobs = 3, kCols = 3;
    std::vector<std::uint8_t> bank(record * kJobs);
    for (int e = 0; e < kJobs; ++e) {
        random_rows(gu, 2 * I, H, rng, bank.data() + e * record);
        random_rows(down, H, I, rng, bank.data() + e * record + 2ULL * I * f.gate_row_bytes);
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * kCols);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (auto& v : x) { v = bf16(normal(rng)); }
    const auto at = [&](int j, int c) { return static_cast<std::size_t>(j * kCols + c) * H; };
    std::vector<std::uint16_t> want(static_cast<std::size_t>(H) * kCols * kJobs, 0);
    for (int j = 0; j < kJobs; ++j) {
        const std::uint16_t* xp[kCols];
        std::uint16_t* yp[kCols];
        for (int c = 0; c < kCols; ++c) {
            xp[c] = x.data() + static_cast<std::size_t>(c) * H;
            yp[c] = want.data() + at(j, c);
        }
        moe::ggml_expert_forward(moe::best_cpu_isa(), moe::kFlashNextShape, bank.data() + j * record, f, j + 1, xp, yp);
    }
    for (const int workers : {1, 3, 16})
    for (const int spin : {1 << 16, 0}) { // 0: idle workers park at once
        moe::CpuExpertTeam team({.workers         = workers,
                                 .max_jobs        = kJobs,
                                 .spin_iterations = spin,
                                 .activation      = moe::ExpertActivation::kA16,
                                 .ggml            = true});
        std::vector<std::uint16_t> got(want.size(), 0);
        std::vector<moe::CpuExpertJob> jobs(kJobs);
        for (int j = 0; j < kJobs; ++j) {
            auto& job  = jobs[static_cast<std::size_t>(j)];
            job.record = bank.data() + j * record;
            job.ggml   = f;
            job.ncols  = j + 1;
            for (int c = 0; c < job.ncols; ++c) {
                job.x[c] = x.data() + static_cast<std::size_t>(c) * H;
                job.y[c] = got.data() + at(j, c);
            }
        }
        for (int round = 0; round < 3; ++round) {
            std::fill(got.begin(), got.end(), std::uint16_t{0});
            team.run(jobs);
            if (got != want) {
                std::fprintf(stderr, "FAIL: the worker team's GGUF route at %d workers (spin %d) differs from ggml_expert_forward\n",
                             workers, spin);
                ++g_failures;
                break;
            }
        }
    }
}

// The expert-only formats' reference decode (ggml_exact.h chunk<F>, which the routes above are held to)
// against ggml_block_oracle.h's transcription of llama.cpp's dequantize_row_*: every element's
// kappa * d * sub * code equals the binary64 formula. infernix_ggml_linear_test qualifies the dense
// formats; IQ2_XXS, IQ2_XS and Q5_0 have no dense route, so they are qualified here.
template <QType F>
void check_reference_decode(std::mt19937& rng) {
    constexpr int kElems = static_cast<int>(infernix::ggml_block_elems(F)), kBytes = static_cast<int>(infernix::ggml_block_bytes(F));
    constexpr int kBlocks = 64;
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(kBlocks) * kBytes);
    random_rows(F, kBlocks, kElems, rng, blocks.data());
    std::vector<double> want(kElems);
    std::size_t bad = 0;
    for (int b = 0; b < kBlocks; ++b) {
        const std::uint8_t* block = blocks.data() + static_cast<std::size_t>(b) * kBytes;
        infernix::test::ggml_oracle::decode_block(F, block, want.data());
        for (int part = 0; part < kElems / 8; ++part) {
            const ggml::Chunk c = ggml::chunk<F>(block, part);
            const double d      = infernix::test::ggml_oracle::f16(c.d);
            for (int j = 0; j < 8; ++j) {
                const double got = std::ldexp(d * c.sub * c.code[j], ggml::kappa_log2(F));
                bad += got != want[static_cast<std::size_t>(8 * part + j)];
            }
        }
    }
    if (bad != 0) {
        std::fprintf(stderr, "FAIL: format %d: %zu of %d reference decodes differ from llama.cpp's formula\n",
                     static_cast<int>(F), bad, kBlocks * kElems);
        ++g_failures;
    }
}

// ggml_encode_column (AVX2 on this CPU when it has it) against canon::a16_column_exponent and a16_value
// split into limbs: the same exponent and limbs for normal, subnormal, zero, signed, wide-range and
// non-finite columns.
void check_encode() {
    std::mt19937 rng(20261028);
    std::uniform_int_distribution<int> bits(0, 0xFFFF);
    std::uniform_real_distribution<float> exponent(-140.0F, 20.0F);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (int kind = 0; kind < 8; ++kind) {
        for (const int n : {moe::kHidden, moe::kIntermediate}) {
            std::vector<std::uint16_t> v(static_cast<std::size_t>(n));
            for (int j = 0; j < n; ++j) {
                std::uint16_t w = 0;
                switch (kind) {
                case 0: w = bf16(normal(rng)); break;
                case 1: w = bf16(std::ldexp(normal(rng), static_cast<int>(exponent(rng)))); break; // incl. subnormals
                case 2: w = static_cast<std::uint16_t>(bits(rng) & 0x807F); break;               // subnormals and zeros only
                case 3: w = j % 3 == 0 ? std::uint16_t{0x8000} : bf16(normal(rng) * 1e-3F); break;
                case 4: w = static_cast<std::uint16_t>(bits(rng)); if ((w & 0x7F80) == 0x7F80) { w &= 0xBFFF; } break;
                case 5: w = 0; break;                                                              // all zero
                case 6: w = bf16(normal(rng)); if (j == n / 2) { w = 0xFF80; } break;              // -inf
                default: w = bf16(normal(rng)); if (j == 7) { w = 0x7FC1; } break;                 // NaN
                }
                v[static_cast<std::size_t>(j)] = w;
            }
            std::vector<moe::CpuLimbSlice> a(static_cast<std::size_t>(n / 32)), b(static_cast<std::size_t>(n / 32));
            std::memset(a.data(), 0, sizeof(moe::CpuLimbSlice) * a.size());
            const int ea = canon::a16_column_exponent(v.data(), n);
            for (int j = 0; j < n; ++j) {
                const std::int32_t x = ea == canon::kA16NonFinite ? 0 : canon::a16_value(v[static_cast<std::size_t>(j)], ea);
                a[static_cast<std::size_t>(j / 32)].lo[j % 32] = static_cast<std::int16_t>(x & 2047);
                a[static_cast<std::size_t>(j / 32)].hi[j % 32] = static_cast<std::int16_t>(x >> 11);
            }
            const int eb = moe::ggml_encode_column(v.data(), n, b.data());
            if (ea != eb || std::memcmp(a.data(), b.data(), sizeof(moe::CpuLimbSlice) * a.size()) != 0) {
                std::fprintf(stderr, "FAIL: the column encode differs from the A16 oracle (kind %d, n %d)\n", kind, n);
                ++g_failures;
            }
        }
    }
}

// --rates [fp8] (information only): the worker team's one-column throughput on cold records (256
// records, past the last-level cache) of the GGUF import's most common pair, or of block-FP8 banks,
// for several worker counts.
void rates(bool fp8) {
    const int H = moe::kHidden, I = moe::kIntermediate;
    const QType gu = fp8 ? QType::FP8_E4M3FN_B128 : QType::GGML_IQ3_S;
    const QType down = fp8 ? QType::FP8_E4M3FN_B128 : QType::GGML_IQ4_NL;
    const moe::GgmlExpertFormat f = format_of(gu, down, moe::kFlashNextShape);
    const std::size_t record = 2ULL * I * f.gate_row_bytes + static_cast<std::size_t>(H) * f.down_row_bytes +
                               (fp8 ? 3ULL * fp8_gate_tiles(moe::kFlashNextShape) * 2 : 0);
    constexpr int kRecords = 256, kMaxJobs = 16, kRounds = 32;
    std::vector<std::uint8_t> bank(record * kRecords);
    std::mt19937 rng(7);
    for (int e = 0; e < kRecords; ++e) {
        if (fp8) {
            random_fp8_record(moe::kFlashNextShape, rng, bank.data() + e * record);
            continue;
        }
        random_rows(gu, 2 * I, H, rng, bank.data() + e * record);
        random_rows(down, H, I, rng, bank.data() + e * record + 2ULL * I * f.gate_row_bytes);
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(H), bf16(0.5F)), y(static_cast<std::size_t>(H) * kMaxJobs);
    // Calls of 16 one-column jobs (the startup rate), and of one and two (a decode call's misses).
    for (const int kJobs : {16, 2, 1}) {
        for (const int workers : {6, 8, 12, 16, 20, 24}) {
            moe::CpuExpertTeam team({.workers = workers, .max_jobs = kMaxJobs, .activation = moe::ExpertActivation::kA16, .ggml = true});
            std::vector<moe::CpuExpertJob> jobs(static_cast<std::size_t>(kJobs));
            const auto fill = [&](int round) {
                for (int k = 0; k < kJobs; ++k) {
                    auto& job  = jobs[static_cast<std::size_t>(k)];
                    job.record = bank.data() + ((round * kJobs + k) * 37 % kRecords) * record;
                    job.ggml   = f;
                    job.ncols  = 1;
                    job.x[0]   = x.data();
                    job.y[0]   = y.data() + static_cast<std::size_t>(k) * H;
                }
            };
            fill(0);
            team.run(jobs);
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kRounds; ++r) {
                fill(r + 1);
                team.run(jobs);
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("team of %2d workers, %2d jobs per call: %.0f experts/s (%.1f GB/s), %.1f us per call\n", workers, kJobs,
                        kRounds * kJobs / s, kRounds * kJobs * static_cast<double>(record) / s / 1e9, s * 1e6 / kRounds);
        }
    }
}

// --columns: one expert call on one thread at 1-8 columns, every supported ISA, for the GGUF pairs of the
// IQ3_S and IQ4_XS imports. Prints µs per call and per column; information only.
void columns() {
    std::mt19937 rng(20261024);
    const int H = moe::kHidden, I = moe::kIntermediate;
    for (const auto& [gu, down] : {std::pair{QType::GGML_IQ3_S, QType::GGML_IQ4_NL},
                                   std::pair{QType::GGML_IQ4_XS, QType::GGML_IQ4_NL}}) {
        const moe::GgmlExpertFormat f{.gate_up = gu, .down = down, .gate_row_bytes = row_bytes(gu, H),
                                      .down_row_bytes = row_bytes(down, I)};
        std::vector<std::uint8_t> record(2ULL * I * f.gate_row_bytes + static_cast<std::size_t>(H) * f.down_row_bytes);
        random_rows(gu, 2 * I, H, rng, record.data());
        random_rows(down, H, I, rng, record.data() + 2ULL * I * f.gate_row_bytes);
        std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * moe::kMaxColumns);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& v : x) { v = bf16(normal(rng)); }
        std::vector<std::uint16_t> y(static_cast<std::size_t>(H) * moe::kMaxColumns);
        for (const auto isa : {moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
            if (!moe::cpu_isa_supported(isa)) { continue; }
            for (int ncols = 1; ncols <= moe::kMaxColumns; ++ncols) {
                const std::uint16_t* xp[moe::kMaxColumns];
                std::uint16_t* yp[moe::kMaxColumns];
                for (int c = 0; c < ncols; ++c) {
                    xp[c] = x.data() + static_cast<std::size_t>(c) * H;
                    yp[c] = y.data() + static_cast<std::size_t>(c) * H;
                }
                moe::ggml_expert_forward(isa, moe::kFlashNextShape, record.data(), f, ncols, xp, yp);
                constexpr int kRepeats = 30;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kRepeats; ++i) { moe::ggml_expert_forward(isa, moe::kFlashNextShape, record.data(), f, ncols, xp, yp); }
                const double us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRepeats;
                std::printf("columns pair (%d, %d) %-12s ncols %d: %8.1f us per call, %7.1f us per column\n",
                            static_cast<int>(gu), static_cast<int>(down), moe::cpu_isa_name(isa), ncols, us, us / ncols);
            }
        }
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_ggml_cpu) {
    if (argc > 1 && std::string(argv[1]) == "--rates") {
        rates(argc > 2 && std::string(argv[2]) == "fp8");
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--columns") {
        columns();
        return 0;
    }
    // --isa NAME (cpu_isa_name, e.g. avx512-vnni): only that ISA's kernels against the oracle and the
    // worker team, for a run under an emulator (Intel SDE) on a CPU without it.
    if (argc > 2 && std::string(argv[1]) == "--isa") {
        g_only_isa = argv[2];
        if (!moe::cpu_isa_supported(moe::best_cpu_isa()) || moe::cpu_isa_name(moe::best_cpu_isa()) != g_only_isa) {
            std::fprintf(stderr, "error: --isa %s is not this CPU's best ISA (%s)\n", argv[2], moe::cpu_isa_name(moe::best_cpu_isa()));
            return 1;
        }
    }
    try {
        std::mt19937 rng(20261011);
        check_reference_decode<QType::GGML_IQ2_XXS>(rng);
        check_reference_decode<QType::GGML_IQ2_XS>(rng);
        check_reference_decode<QType::GGML_Q5_0>(rng);
        const std::pair<QType, QType> pairs[] = {
            {QType::GGML_IQ2_XXS, QType::GGML_IQ4_NL}, {QType::GGML_IQ2_XXS, QType::GGML_Q2_0},
            {QType::GGML_IQ2_XS, QType::GGML_IQ4_NL},  {QType::GGML_IQ2_XS, QType::GGML_Q2_0},
            {QType::GGML_IQ2_S, QType::GGML_IQ4_NL},   {QType::GGML_IQ2_S, QType::GGML_Q2_0},
            {QType::GGML_IQ3_XXS, QType::GGML_IQ4_NL}, {QType::GGML_IQ3_XXS, QType::GGML_Q2_0},
            {QType::GGML_IQ3_S, QType::GGML_IQ4_NL},   {QType::GGML_IQ3_S, QType::GGML_Q2_0},
            {QType::GGML_IQ4_XS, QType::GGML_IQ4_NL},  {QType::GGML_IQ4_XS, QType::GGML_Q2_0},
            {QType::GGML_IQ2_XXS, QType::GGML_Q5_0}, {QType::GGML_IQ2_XS, QType::GGML_Q5_0},
            {QType::GGML_IQ2_S, QType::GGML_Q5_0}, {QType::GGML_IQ3_XXS, QType::GGML_Q5_0},
            {QType::GGML_IQ3_S, QType::GGML_Q5_0}, {QType::GGML_IQ4_XS, QType::GGML_Q5_0}};
        for (const auto& [gu, down] : pairs) { run(gu, down, rng); }
        run(QType::FP8_E4M3FN_B128, QType::FP8_E4M3FN_B128, rng); // block-FP8 banks (cpu/fp8_expert.h)
        run(QType::FP8_E4M3FN_B128, QType::FP8_E4M3FN_B128, rng, moe::kQwen4_35BShape);
        check_refusals();
        check_team_ggml(rng);
        check_encode();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d ggml CPU expert checks failed\n", g_failures);
        return 1;
    }
    std::printf("ggml CPU experts: every format pair, ISA and width bit-equal to the exact expert\n");
    return 0;
}
