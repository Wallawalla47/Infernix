#include "ops/op_family.h"
#include "infernix/ops/lossless_ops.h"
#include "infernix/ops/qsa_index_select_fp8.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ops = infernix::ops;
namespace t   = infernix::test;
using infernix::DType;
using infernix::Tensor;
using Byte      = std::uint8_t;
constexpr int D = 128, H = 4, K = 2048, Max = 1 << 20;

double decode(int code) {
    const int exponent = (code >> 3) & 15, mantissa = code & 7;
    const double value = std::ldexp(exponent ? 8 + mantissa : mantissa, std::max(1, exponent) - 10);
    return code & 128 ? -value : value;
}

enum class Change { None, HalfRelu, NoScale, PositiveWeights, HigherId };

struct Fixture {
    int bound, width, columns, pages, stride;
    std::vector<int> positions, tables, rows;
    std::vector<Byte> queries, keys;
    std::vector<float> factors, scales;

    Fixture(int limit, int w, std::vector<int> lengths)
        : bound(limit), width(w), columns(static_cast<int>(lengths.size())),
          pages((limit + 63) / 64), stride(pages + 3), positions(lengths), tables(stride * 2, -1),
          rows(columns / w), queries(columns * H * D), keys(pages * 64 * D), factors(columns * H),
          scales(pages * 64) {
        unsigned state = 931;
        auto next      = [&] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        for (int& p : positions) { --p; }
        for (int i = 0; i < pages; ++i) {
            tables[i]          = pages - 1 - i;
            tables[stride + i] = (i + 3) % pages;
        }
        for (int b = 0; b < columns / w; ++b) { rows[b] = (b + 1) % 2; }
        // Dyadic dot products exact in FP32. Include a head with opposite
        // partials and a distinct negative-only column for signed ordering.
        constexpr Byte codes[]    = {0, 128, 32, 160, 48, 176, 56, 184, 60, 188, 64, 192};
        constexpr float weights[] = {-0.75F, 1.25F, -1.5F, 0.5F};
        for (int c = 0; c < columns; ++c) {
            for (int h = 0; h < H; ++h) {
                factors[c * H + h] = c % 5 == 1   ? -std::abs(weights[h])
                                     : c % 5 == 2 ? -0.0F
                                                  : weights[h];
                for (int d = 0; d < D; ++d) {
                    queries[(c * H + h) * D + d] =
                        h == 0 ? (d < 64 ? 56 : 184) : codes[next() % 12];
                }
            }
        }
        for (int s = 0; s < pages * 64; ++s) {
            scales[s] = std::ldexp(1.0F, static_cast<int>(next() % 11) - 5);
            for (int d = 0; d < D; ++d) { keys[s * D + d] = codes[next() % 12]; }
            if (s % 89 == 0) {
                std::fill_n(keys.begin() + s * D, D, Byte{0});
                scales[s] = 0;
            } else if (s % 89 == 1 || s % 89 == 2) {
                std::fill_n(keys.begin() + s * D, D, Byte{0});
                keys[s * D] = 56;
                scales[s]   = s % 89 == 1 ? 0x1p-126F : 0x1p120F;
            } else if (s % 89 == 3) {
                std::fill_n(keys.begin() + s * D, D, Byte{0});
                keys[s * D]      = 64;
                keys[s * D + 64] = 68; // +2 -3 in head 0
            }
        }
    }

    // Independent FP64 arithmetic on the represented codes. Sort all
    // eligible positions globally, without sharding or a radix encoding.
    std::vector<int> oracle(int c, Change change = Change::None) const {
        const int n = positions[c] + 1;
        if (n <= K) { return std::vector<int>(K, -1); }
        std::array<double, 256> lut{};
        for (int i = 0; i < 256; ++i) { lut[i] = decode(i); }
        double q[H][D];
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < D; ++d) { q[h][d] = lut[queries[(c * H + h) * D + d]]; }
        }
        std::vector<double> scores(n);
        for (int i = 0; i < n; ++i) {
            const int slot = 64 * tables[rows[c / width] * stride + i / 64] + i % 64;
            double x[D];
            for (int d = 0; d < D; ++d) { x[d] = lut[keys[slot * D + d]]; }
            double score = 0;
            for (int h = 0; h < H; ++h) {
                double a = 0, b = 0;
                for (int d = 0; d < D / 2; ++d) {
                    a += q[h][d] * x[d];
                    b += q[h][d + 64] * x[d + 64];
                }
                const double dot = change == Change::HalfRelu ? std::max(0.0, a) + std::max(0.0, b)
                                                              : std::max(0.0, a + b);
                const double w   = factors[c * H + h];
                score += dot * (change == Change::PositiveWeights ? std::abs(w) : w);
            }
            scores[i] = change == Change::NoScale ? score : score * scales[slot];
        }
        std::vector<int> result(n);
        std::iota(result.begin(), result.end(), 0);
        std::partial_sort(result.begin(), result.begin() + K, result.end(), [&](int a, int b) {
            if (scores[a] != scores[b]) { return scores[a] > scores[b]; }
            return change == Change::HigherId ? a > b : a < b;
        });
        result.resize(K);
        std::sort(result.begin(), result.end());
        return result;
    }
};

template <class Call>
void reject(Call call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid selector contract accepted");
}

void sensitivity(const Fixture& f) {
    for (const Change change :
         {Change::HalfRelu, Change::NoScale, Change::PositiveWeights, Change::HigherId}) {
        const int c        = change == Change::HigherId ? 2 : 0;
        const auto ids     = f.oracle(c);
        const auto changed = f.oracle(c, change);
        std::vector<int> missing(K);
        const auto end = std::set_difference(ids.begin(), ids.end(), changed.begin(), changed.end(),
                                             missing.begin());
        if (end == missing.begin()) { throw std::runtime_error("insensitive selector fixture"); }
        std::printf("CPU change %d displaced %d winners\n", static_cast<int>(change),
                    static_cast<int>(end - missing.begin()));
    }
}

void run(Fixture f, bool graph = false, bool exact = false, const std::vector<bool>& last_wins = {}) {
    const int columns = f.columns;
    auto dq = t::to_device(f.queries), df = t::to_device(f.factors), dk = t::to_device(f.keys),
         ds = t::to_device(f.scales), dp = t::to_device(f.positions), dt = t::to_device(f.tables),
         dr = t::to_device(f.rows);
    const Tensor q(dq.p, DType::FP8_E4M3FN, {D, H, columns}),
        factors(df.p, DType::FP32, {H, columns}), k(dk.p, DType::FP8_E4M3FN, {D, 64, 1, f.pages}),
        scales(ds.p, DType::FP32, {1, 64, 1, f.pages});
    ops::QsaBatch batch;
    batch.batch         = columns / f.width;
    batch.width         = f.width;
    batch.block_tables  = Tensor(dt.p, DType::I32, {f.stride, 2});
    batch.table_rows    = Tensor(dr.p, DType::I32, {batch.batch});
    batch.positions     = Tensor(dp.p, DType::I32, {columns});
    batch.context_bound = f.bound == Max ? 0 : f.bound;
    const auto bytes    = ops::qsa_index_select_fp8_scratch_bytes(columns, f.bound);
    t::GuardedDeviceBuffer work(bytes), out(columns * K * sizeof(int)),
        count(columns * sizeof(int));
    Tensor ids(out.data(), DType::I32, {K, columns}), counts(count.data(), DType::I32, {columns});
    const int words = (f.bound + 31) / 32;
    t::GuardedDeviceBuffer bits(exact ? columns * words * sizeof(unsigned) : 0);
    Tensor mask(bits.data(), DType::I32, {words, columns});
    auto launch = [&](cudaStream_t stream, std::size_t capacity) {
        const auto select = exact ? ops::lossless_qsa_index_select_fp8 : ops::qsa_index_select_fp8;
        select(q, factors, k, scales, batch, Max, bytes ? work.data() : nullptr, capacity, ids, counts, stream);
        if (exact) { ops::lossless_qsa_index_mask(ids, counts, mask, stream); }
    };
    if (bytes) {
        reject([&] { launch(nullptr, bytes - 1); });
    }
    batch.block_tables = Tensor(dt.p, DType::I32, {1, 2});
    if (f.bound > 64) {
        reject([&] { launch(nullptr, bytes); });
    }
    batch.block_tables      = Tensor(dt.p, DType::I32, {f.stride, 2});
    const std::string label = std::string(exact ? "lossless " : "") + "bound=" + std::to_string(f.bound) +
                              " T=" + std::to_string(columns);
    auto check              = [&] {
        const auto actual = t::from_device<int>(out.data(), columns * K);
        const auto sizes  = t::from_device<int>(count.data(), columns);
        const auto packed = exact ? t::from_device<unsigned>(bits.data(), columns * words) : std::vector<unsigned>{};
        for (int c = 0; c < columns; ++c) {
            std::vector<int> expected(K);
            if (last_wins.empty()) {
                expected = f.oracle(c);
            } else {
                std::iota(expected.begin(), expected.end(), 0);
                if (last_wins.at(c)) { expected.back() = f.positions[c]; }
            }
            if (sizes[c] != (f.positions[c] < K ? -1 : K)) {
                throw std::runtime_error(label + " count " + std::to_string(c));
            }
            if (exact) {
                std::vector<unsigned> want(words, sizes[c] < 0 ? ~0U : 0U);
                if (sizes[c] > 0) {
                    for (int id : expected) { want[id / 32] |= 1U << (id % 32); }
                }
                if (!std::equal(want.begin(), want.end(), packed.begin() + c * words)) {
                    throw std::runtime_error(label + " mask " + std::to_string(c));
                }
            }
            for (int i = 0; i < K; ++i) {
                if (actual[c * K + i] != expected[i]) {
                    throw std::runtime_error(label + " column " + std::to_string(c) + " id " +
                                             std::to_string(i) + " expected " +
                                             std::to_string(expected[i]) + " got " +
                                             std::to_string(actual[c * K + i]));
                }
            }
        }
        if (out.verify_guards(label) || count.verify_guards(label) || work.verify_guards(label) ||
            bits.verify_guards(label)) {
            throw std::runtime_error(label + " guard");
        }
    };
    out.fill(0xff);
    count.fill(0);
    launch(nullptr, bytes);
    t::cuda_synchronize();
    check();
    if (graph) {
        cudaStream_t stream = nullptr;
        t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "selector stream");
        {
            infernix::DecodeGraphDefinition def;
            infernix::DecodeGraphExecutable exec;
            def.capture(stream, [&] { launch(stream, bytes); });
            exec.instantiate(def);
            for (int pass = 0; pass < 2; ++pass) {
                if (pass) {
                    // Change lengths and physical mapping, leaving stale
                    // winners in scratch. Keep packed positions consecutive.
                    if (f.width == 1) {
                        std::reverse(f.positions.begin(), f.positions.end());
                    } else {
                        for (int& p : f.positions) { p -= 1024; }
                    }
                    for (int& row : f.rows) { row = 1 - row; }
                    dp.copy_from_host(f.positions.data(), dp.bytes);
                    dr.copy_from_host(f.rows.data(), dr.bytes);
                }
                out.fill(0xff);
                count.fill(0);
                exec.launch(stream);
                t::cuda_synchronize(stream);
                check();
            }
        }
        t::cuda_check(cudaStreamDestroy(stream), "selector destroy");
    }
    if (t::from_device<Byte>(dq, f.queries.size()) != f.queries ||
        t::from_device<float>(df, f.factors.size()) != f.factors ||
        t::from_device<Byte>(dk, f.keys.size()) != f.keys ||
        t::from_device<float>(ds, f.scales.size()) != f.scales ||
        t::from_device<int>(dt, f.tables.size()) != f.tables ||
        t::from_device<int>(dr, f.rows.size()) != f.rows ||
        t::from_device<int>(dp, f.positions.size()) != f.positions) {
        throw std::runtime_error(label + " input changed");
    }
    std::printf("PASS %s scratch=%zu graph=%d\n", label.c_str(), bytes, static_cast<int>(graph));
}

// Only the final key is nonzero. Each row either displaces the
// 2,048th zero or ties it and loses by ID. Its score is known without
// relying on a floating point sum with a bounded exponent range.
Fixture rounding_edges() {
    Fixture f(8193, 1, {8193, 8193, 8193, 8193});
    std::fill(f.rows.begin(), f.rows.end(), 0);
    std::fill(f.queries.begin(), f.queries.end(), Byte{0});
    std::fill(f.keys.begin(), f.keys.end(), Byte{0});
    std::fill(f.scales.begin(), f.scales.end(), 1.0F);
    const int base = 64 * f.tables[8192 / 64] * D;
    auto* key = f.keys.data() + base;
    key[0] = key[2] = 126; // 448
    key[1] = 1;            // 2^-9
    key[3] = 56;           // 1
    key[4] = 8;            // 2^-6
    auto q = [&](int c, int h) { return f.queries.data() + (c * H + h) * D; };
    // 448² + 2^-18 - 448² = 2^-18. The FP32 lane chain loses the middle term.
    q(0, 0)[0] = 126;
    q(0, 0)[1] = 1;
    q(0, 0)[2] = 254;
    // Head sum 2^80 + 1 - 2^80 = 1, lost even by a serial FP64 reduction.
    q(1, 0)[3] = q(1, 1)[3] = q(1, 2)[3] = 56;
    // Dot RN(64 + 2^-18) = 64. Subtracting 64 must leave a tie.
    q(2, 0)[3] = q(2, 1)[3] = 104;
    q(2, 0)[1] = 1;
    // Product RN((1 + 2^-12)^2) = 1 + 2^-11, another tie.
    q(3, 0)[3] = q(3, 1)[3] = 56;
    q(3, 0)[4] = 8;
    f.factors = {1, 0, 0, 0, 0x1p80F, 1, -0x1p80F, 0, 1, -1, 0, 0,
                 1 + 0x1p-12F, -(1 + 0x1p-11F), 0, 0};
    return f;
}

// Two scores one FP32 ULP apart, with the higher scores later in each
// group of four. A third column exercises E4M3 extremes. The last key
// must win as soon as it becomes visible.
Fixture boundaries(int n) {
    Fixture f(n, 1, {n - 1, n, n});
    std::fill(f.queries.begin(), f.queries.end(), Byte{0});
    std::fill(f.keys.begin(), f.keys.end(), Byte{0});
    std::fill(f.scales.begin(), f.scales.end(), 1.0F);
    for (int& row : f.rows) { row = 1; }
    for (int c = 0; c < 2; ++c) {
        f.queries[c * H * D]           = 56;
        f.queries[(c * H + 1) * D + 1] = 56;
        f.factors[c * H]               = 1;
        f.factors[c * H + 1]           = 0x1p-23F;
    }
    f.queries[2 * H * D + 2] = 126;
    f.factors[2 * H]         = 1;
    for (int i = 0; i < f.bound; ++i) {
        const int s       = 64 * f.tables[f.stride + i / 64] + i % 64;
        f.keys[s * D]     = i == n - 1 ? 126 : 56;
        f.keys[s * D + 1] = i % 4 == 3 ? 56 : 0;
        f.keys[s * D + 2] = static_cast<Byte>((i % 127) | (i % 2 ? 128 : 0));
    }
    return f;
}

Fixture signed_zeros() {
    Fixture f(8193, 1, {8193});
    std::fill(f.keys.begin(), f.keys.end(), Byte{0});
    for (int s = 0; s < f.pages * 64; ++s) { f.scales[s] = s % 2 ? 0.0F : -0.0F; }
    return f;
}

// All finite E4M3 codes, with one large entry per vector. Vary the scale
// independently of the codes, and fold query scales and BF16 head weights
// into the actual public FP32 factors before the independent reference.
Fixture wide_range() {
    Fixture f(12345, 4, {12342, 12343, 12344, 12345, 8190, 8191, 8192, 8193});
    std::mt19937 random(8128);
    auto fill = [&](std::vector<Byte>& data) {
        for (auto& x : data) {
            const unsigned v = random();
            x                = static_cast<Byte>((v & 128) | ((v >> 8) % 127));
        }
        for (std::size_t i = 0; i < data.size(); i += D) { data[i + random() % D] = 126; }
    };
    fill(f.queries);
    fill(f.keys);
    auto scale = [&] { return std::ldexp(1.0F, -8 + static_cast<int>(random() % 4)); };
    for (float& value : f.scales) { value = scale(); }
    for (float& factor : f.factors) {
        const float weight = (static_cast<int>(random() % 255) - 127) / 64.0F;
        factor             = (weight * scale()) * static_cast<float>(1.0 / std::sqrt(512.0));
    }
    return f;
}

} // namespace

INFERNIX_OP_TEST(qsa_index_select_fp8) {
    reject([] { (void)ops::qsa_index_select_fp8_scratch_bytes(0, 1); });
    reject([] { (void)ops::qsa_index_select_fp8_scratch_bytes(1, Max + 1); });
    // A graph may use a tighter live bound than the one planned at
    // startup. Crossing a shard boundary must never shrink the budget.
    for (int columns : {1, 16, 17, 121, 1024, 1089, 16384}) {
        std::size_t last = 0;
        for (int bound = 8192; bound <= Max; bound += 8192) {
            const auto bytes = ops::qsa_index_select_fp8_scratch_bytes(columns, bound);
            if (bytes < last || bytes > (34U << 20)) { throw std::runtime_error("selection workspace envelope"); }
            last = bytes;
        }
    }
    const Fixture varied(16453, 1, {16453, 8193, 16452, 2048, 2049, 8191, 8192, 16384});
    sensitivity(varied);
    if (t::cuda_unavailable()) { return 77; }
    run(Fixture(2049, 3, {2047, 2048, 2049}));
    run(boundaries(2049));
    run(boundaries(8193));
    run(signed_zeros());
    run(wide_range(), true);
    for (int n : {8191, 8192, 8193, 131071, 131072, 131073, 524288, Max}) {
        run(Fixture(n, 1, {n}));
    }
    run(varied, true);
    std::vector<int> single_shard(129);
    std::iota(single_shard.begin(), single_shard.end(), 1984);
    run(Fixture(8192, 129, single_shard), true);
    for (int columns : {15, 16, 17}) {
        std::vector<int> lengths(columns);
        std::iota(lengths.begin(), lengths.end(), 9100);
        run(Fixture(9200, columns, lengths), columns == 17);
    }
    run(Fixture(133121, 1, {133121, 131073, 132000, 8193, 2048, 1}), true);
    // A single graph can finish different rows in the leaf, first merge
    // or second merge. Cross both fan sizes with partial last lists.
    for (int columns : {8, 17}) {
        std::vector<int> lengths{8192, 8193, 32768, 32769, 40959, 40960, 40961, 160000};
        lengths.resize(columns, 2049);
        const Fixture mixed(160000, 1, lengths);
        run(mixed, true);
        run(mixed, true, true);
    }
    // Cross the query-group seam on a full and a partial merge
    // tree. Only rows near the seam need to score long histories.
    for (const auto bound : {16384, 133121}) {
        const int rows = bound == 16384 ? 274 : 30;
        std::vector<int> lengths(rows * 4);
        for (int row = 0; row < rows; ++row) {
            std::iota(lengths.begin() + 4 * row, lengths.begin() + 4 * (row + 1),
                      row >= rows - 3 ? bound - 3 : 2045);
        }
        const Fixture seam(bound, 4, lengths);
        run(seam, true);
        run(seam, true, true);
    }
    run(rounding_edges(), false, true, {true, true, false, false});
    // The dot and the weighted product are exactly halfway. A move
    // upward wins the tie against key 2047. With the documented draw
    // keyed by each exact value, seed 2 gives (0.1724, 0.4025), seed
    // 4 (0.9480, 0.3105) and seed 5 (0.3855, 0.8100).
    constexpr auto attention = static_cast<unsigned>(ops::LosslessNoiseUnit::Attention);
    ops::lossless_set_noise(2, attention, 1.0F);
    run(rounding_edges(), false, true, {true, true, true, true});
    ops::lossless_set_noise(2, attention, 0.5F);
    run(rounding_edges(), false, true, {true, true, true, false});
    ops::lossless_set_noise(4, attention, 1.0F);
    run(rounding_edges(), false, true, {true, true, false, true});
    ops::lossless_set_noise(5, attention, 1.0F);
    run(rounding_edges(), false, true, {true, true, true, false});
    ops::lossless_set_noise(2, ops::kAllLosslessNoiseUnits ^ attention, 1.0F);
    run(rounding_edges(), false, true, {true, true, false, false});
    ops::lossless_set_noise_seed(0);
    run(rounding_edges(), false, true, {true, true, false, false});
    run(rounding_edges(), false, false, {false, false, false, false});
    run(Fixture(2049, 3, {2047, 2048, 2049}), false, true);
    run(signed_zeros(), false, true);
    run(varied, true, true);
    run(Fixture(Max, 1, {Max}), false, true);
    std::puts("OK qsa_index_select_fp8 CUDA");
    return 0;
}
