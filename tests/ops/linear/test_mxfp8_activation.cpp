// Dynamic MXFP8 codes and scale bytes. Exhaust every finite BF16 peak,
// including both sides of the 448 power-of-two thresholds. Use only
// scalar FP64 values and distances to adjacent represented E4M3 codes.
#include "ops/op_family.h"
#include "core/decode_graph.h"
#include "infernix/ops/mxfp8_activation.h"
#include "infernix/ops/mxfp8_product.h"
#include "ops/linear/linear_test_common.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;
namespace t = infernix::test;

double magnitude(std::uint16_t x) {
    const int exp = (x >> 7) & 255;
    return std::ldexp((exp ? 128 : 0) + (x & 127), std::max(1, exp) - 134);
}

int nearest(double x) {
    static const auto values = [] {
        std::array<double, 127> lut{};
        for (int i = 0; i < 127; ++i) {
            const int exp = i >> 3;
            lut[i] = std::ldexp((exp ? 8 : 0) + (i & 7), std::max(1, exp) - 10);
        }
        return lut;
    }();
    const auto hi = std::lower_bound(values.begin(), values.end(), x);
    if (hi == values.end()) { return 126; }
    if (hi == values.begin()) { return 0; }
    const int code = static_cast<int>(hi - values.begin());
    const double midpoint = (*hi + *(hi - 1)) * 0.5;
    return code - (x < midpoint || (x == midpoint && (code & 1)));
}

void run(int k, int tokens, ops::Mxfp8ZeroScale zero) {
    const int n = k * tokens;
    t::GuardedDeviceBuffer x(n * 2), q(n), s(n / 32);
    const Tensor input(x.data(), DType::BF16, {k, tokens});
    Tensor codes(q.data(), DType::FP8_E4M3FN, {k, tokens}), scales(s.data(), DType::U8, {k / 32, tokens});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "activation stream");
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
    def.capture(stream, [&] { ops::mxfp8_activation(input, codes, scales, zero, stream); });
    exec.instantiate(def);
    for (int pass : {0, 1}) {
        std::vector<std::uint16_t> words(n);
        for (int g = 0; g < n / 32; ++g) {
            const int peak = pass ? 0x7f7f - g % 0x7f80 : g % 0x7f80;
            for (int j = 0; j < 32; ++j) {
                const int offset = j < 16 ? j : j == 31 ? peak : 8 + 160 * (j - 16);
                const int i = g * 32 + ((j + g) % 32);
                words[i] = static_cast<std::uint16_t>(std::max(0, peak - offset) | (((i ^ pass) & 1) << 15));
            }
        }
        x.copy_from_host(words.data(), x.bytes());
        q.fill(0xff);
        s.fill(0xff);
        if (pass) { exec.launch(stream); }
        else { ops::mxfp8_activation(input, codes, scales, zero, stream); }
        t::cuda_synchronize(stream);
        const auto got = t::from_device<std::uint8_t>(q.data(), n);
        const auto exponents = t::from_device<std::uint8_t>(s.data(), n / 32);
        for (int g = 0; g < n / 32; ++g) {
            double peak = 0;
            for (int j = 0; j < 32; ++j) { peak = std::max(peak, magnitude(words[g * 32 + j])); }
            int e = 0;
            while (std::ldexp(448.0, e - 127) < peak) { ++e; }
            if (exponents[g] != e) {
                std::fprintf(stderr, "K=%d group=%d exponent=%u expected=%d\n", k, g, unsigned(exponents[g]), e);
                throw std::runtime_error("wrong MXFP8 scale");
            }
            for (int i = g * 32; i < (g + 1) * 32; ++i) {
                const bool flush = zero == ops::Mxfp8ZeroScale::FlushToZero && e == 0;
                const int want = nearest(flush ? 0 : std::ldexp(magnitude(words[i]), 127 - e)) | ((words[i] >> 8) & 128);
                if (got[i] != want) {
                    std::fprintf(stderr, "K=%d word=%d code=%u expected=%d\n", k, i, unsigned(got[i]), want);
                    throw std::runtime_error("wrong MXFP8 code");
                }
            }
        }
        if (x.verify_guards("input") || q.verify_guards("codes") || s.verify_guards("scales") ||
            words != t::from_device<std::uint16_t>(x.data(), n)) {
            throw std::runtime_error("MXFP8 bounds or input preservation");
        }
    }
    t::cuda_check(cudaStreamDestroy(stream), "destroy stream");
    std::printf("PASS MXFP8 K=%d T=%d eager and graph, %d groups per pass\n", k, tokens, n / 32);
}
// Two products far outside binary32 cancel. Only the small middle
// contribution, with a different sign and scale per row, survives.
void products(int k, bool expert, int spread = 0) {
    const int rows = expert ? (k == 768 ? 4096 : 768) : 32;
    const int groups = k / 32;
    std::vector<std::uint8_t> x(2 * k), ex(2 * groups, 127);
    for (int t = 0; t < 2; ++t) {
        x[t * k] = x[t * k + 64] = 126;
        ex[t * groups] = ex[t * groups + 2] = 227;
        x[t * k + 32 + 31] = t ? 184 : 56;
        if (spread) {
            std::fill_n(x.begin() + t * k, k, t ? 254 : 126); // +/-448
            ex[t * groups] = 127;
            std::fill_n(ex.begin() + t * groups + 1, groups - 1, static_cast<std::uint8_t>(127 + spread));
        }
    }
    auto codes = t::to_device(x), scales = t::to_device(ex);
    Tensor q(codes.p, DType::FP8_E4M3FN, {k, 2}), s(scales.p, DType::U8, {groups, 2});
    std::vector<std::uint16_t> expected(rows * 2);
    for (int i = 0; i < rows; ++i) {
        const int mag = ((122 + i % 16) << 7) | (expert ? 0 : (i % 8) << 4);
        expected[i] = static_cast<std::uint16_t>(mag | ((i / 8 % 2) << 15));
        expected[rows + i] = expected[i] ^ 0x8000;
        if (spread) {
            // Each term is 448 times 448 or 6. The first 32 terms
            // have unit scale. The others all have scale 2^spread.
            // These integer sums are exactly representable in FP64.
            const double sum = 448.0 * (expert ? 6 : 448) * (32 + std::ldexp(double(k - 32), spread));
            const int e = std::ilogb(sum);
            const int significand = static_cast<int>(std::nearbyint(std::ldexp(sum, 7 - e)));
            expected[i] = static_cast<std::uint16_t>((126 + e) * 128 + significand);
            expected[rows + i] = expected[i] | 0x8000;
        }
    }
    t::GuardedDeviceBuffer output(2 * expected.size());
    Tensor y(output.data(), DType::BF16, {rows, 2});
    if (!expert) {
        auto w = t::linear::make_mxfp8_weight(rows, k, 919);
        std::fill(w.payload.begin(), w.payload.begin() + rows * k, 0);
        std::fill(w.payload.begin() + rows * k, w.payload.end(), 127);
        for (int i = 0; i < rows; ++i) {
            auto* data = w.payload.data() + i * k;
            auto* exp = w.payload.data() + rows * k + i / 16 * groups * 16 + i % 16;
            data[0] = 126;
            data[64] = 254;
            exp[0] = exp[32] = 227;
            data[63] = static_cast<std::uint8_t>((56 + i % 8) | ((i / 8 % 2) << 7));
            exp[16] = static_cast<std::uint8_t>(122 + i % 16);
        }
        if (spread) {
            std::fill_n(w.payload.begin(), rows * k, 126);
            std::fill(w.payload.begin() + rows * k, w.payload.end(), 127);
        }
        auto mem = t::to_device(w.payload);
        ops::lossless_mxfp8_product(q, s, w.device_weight(mem.p), y, nullptr);
        t::cuda_synchronize();
    } else {
        constexpr int half = 768 * 4096 / 32 * 17;
        std::vector<std::uint8_t> record(2 * half);
        auto* data = record.data() + (k == 768 ? 0 : half);
        for (int i = 0; i < half; i += 272) { std::fill_n(data + i + 256, 16, 127); }
        for (int i = 0; i < rows; ++i) {
            auto* u = data + i / 16 * groups * 272;
            const auto shift = i % 16 < 8 ? 0 : 4;
            const auto at = 4 * (i % 8);
            u[at] |= 7 << shift;
            u[544 + at] |= 15 << shift;
            u[256 + i % 16] = u[544 + 256 + i % 16] = 198;
            u[272 + 224 + at + 3] |= (shift ? 10 : 2) << shift;
            u[272 + 256 + i % 16] = static_cast<std::uint8_t>(122 + i % 16);
        }
        if (spread) {
            for (int i = 0; i < half; i += 272) {
                std::fill_n(data + i, 256, 0x77);
                std::fill_n(data + i + 256, 16, 127);
            }
        }
        auto mem = t::to_device(record);
        const ops::LosslessTile tile{static_cast<const std::uint8_t*>(mem.p), {}};
        auto tiles = t::to_device(std::vector<ops::LosslessTile>{tile});
        std::vector<int> mapping(64, -1);
        mapping[9] = 1;
        mapping[61] = 0;
        auto map = t::to_device(mapping);
        ops::lossless_mxfp4_mxfp8_tiles(q, s, static_cast<int*>(map.p), 64,
                                        static_cast<ops::LosslessTile*>(tiles.p), y, static_cast<int*>(map.p), nullptr);
        t::cuda_synchronize();
    }
    if (output.verify_guards("MX product") ||
        t::from_device<std::uint16_t>(output.data(), expected.size()) != expected) {
        throw std::runtime_error("MX product cancellation or scale placement");
    }
    std::printf("PASS MX product K=%d rows=%d expert=%d spread=%d\n", k, rows, expert, spread);
}
// The rounding in place gives the CPU's values bit for bit: groups at every scale, zeros and subnormals, both signs, ties, peaks around
// 448 of a scale, and groups with an Inf or NaN, which stay. Rounded values round to themselves.
void rounding(int k, int tokens) {
    std::mt19937 random(77 + k);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * tokens);
    for (std::size_t g = 0; g < x.size(); g += 32) {
        const unsigned top = random() % 255, spread = 1 + random() % 24;
        for (int i = 0; i < 32; ++i) {
            const unsigned exponent = top > random() % spread ? top - random() % std::min(top + 1, spread) : 0;
            x[g + i] = static_cast<std::uint16_t>((random() & 1U) << 15 | exponent << 7 | random() % 128);
        }
        const auto pick = random() % 40;
        if (pick == 0) { std::fill_n(x.begin() + static_cast<std::ptrdiff_t>(g), 32, static_cast<std::uint16_t>(random() % 2 ? 0x8000 : 0)); }
        if (pick == 1) { x[g + random() % 32] = 0x7f80; }
        if (pick == 2) { x[g + random() % 32] = 0xffc0; }
        if (pick >= 3 && pick < 10) { x[g + random() % 32] = static_cast<std::uint16_t>(top << 7 | (95 + random() % 3)); }
        if (pick == 10) { for (int i = 0; i < 32; ++i) { x[g + i] = static_cast<std::uint16_t>((random() & 1U) << 15 | random() % (9 * 128)); } }
    }
    std::vector<std::uint16_t> want(x.size());
    for (int c = 0; c < tokens; ++c) {
        ops::offloaded_moe::mxfp8_round(x.data() + static_cast<std::size_t>(c) * k, k, want.data() + static_cast<std::size_t>(c) * k);
    }
    auto device = t::to_device(x);
    Tensor values(device.p, DType::BF16, {k, tokens});
    for (int pass = 0; pass < 2; ++pass) {
        ops::mxfp8_round(values, nullptr);
        t::cuda_synchronize();
        const auto got = t::from_device<std::uint16_t>(device.p, x.size());
        const auto at  = static_cast<std::size_t>(std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin());
        if (at != got.size()) {
            unsigned peak = 0;
            for (std::size_t i = at / 32 * 32; i < at / 32 * 32 + 32; ++i) { peak = std::max(peak, x[i] & 0x7fffU); }
            char line[160];
            std::snprintf(line, sizeof(line), "%s: %04x in a group with peak %04x gives %04x, the CPU %04x",
                          pass == 0 ? "MXFP8 rounding" : "rounded values again", x[at], peak, got[at], want[at]);
            throw std::runtime_error(line);
        }
    }
    if (want == x) { throw std::runtime_error("the rounding's inputs need none"); }
    std::printf("PASS MXFP8 rounding K=%d T=%d\n", k, tokens);
}
} // namespace

INFERNIX_OP_TEST(mxfp8_activation) {
    if (t::cuda_unavailable()) { return 77; }
    rounding(768, 4096);
    rounding(4096, 640);
    for (int k : {3072, 4096, 12288}) {
        for (int spread : {0, 13, 14}) { products(k, false, spread); }
    }
    for (int k : {768, 4096}) {
        for (int spread : {0, 29, 30}) { products(k, true, spread); }
    }
    for (auto zero : {ops::Mxfp8ZeroScale::MinimumPower, ops::Mxfp8ZeroScale::FlushToZero}) {
        run(768, 17, zero);
        run(3072, 340, zero);
        run(4096, 1, zero);
        run(12288, 129, zero);
    }
    return 0;
}
