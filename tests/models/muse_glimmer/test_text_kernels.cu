// The target forward's small kernels (execution/text_kernels.h) against FP64 oracles at the model's widths: the RG16
// embedding rows, the scale-free norm, the rotary table, the Q/K/V split into scattered cache rows, SwiGLU, the last
// residual's sum and the softcap. Rows a kernel does not name must keep their bytes. The lossless route's kernels
// (execution/lossless_kernels.h) match exactly.

#include "core/arena.h"
#include "core/device.h"
#include "models/muse_glimmer/execution/lossless_kernels.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "models/muse_glimmer/geometry.h"

#include "ops/kv_row_reference.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::muse_glimmer;
namespace tk = infernix::models::muse_glimmer::kernels;

constexpr int H = kTargetHiddenSize, I = kTargetIntermediate, D = kTargetHeadDim;
constexpr int Q = kTargetQueryHeads * D, KV = kTargetKvHeads * D, QKVG = 2 * Q + 2 * KV;
constexpr std::uint16_t kGuard = 0x7e5a;

std::uint16_t to_bf16(float value) {
    const auto b = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
double from_bf16(std::uint16_t value) { return std::bit_cast<float>(std::uint32_t{value} << 16); }
double from_fp16(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
    return h & 0x8000 ? -v : v;
}

template <class T>
struct Device {
    DeviceBuffer buffer;
    std::size_t size;
    explicit Device(const std::vector<T>& values) : buffer(values.size() * sizeof(T)), size(values.size()) {
        CUDA_CHECK(cudaMemcpy(buffer.p, values.data(), size * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize()); // the copy returns once staged
    }
    T* data() { return static_cast<T*>(buffer.p); }
    std::vector<T> read() {
        std::vector<T> out(size);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(out.data(), buffer.p, size * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

void near(double got, double want, double tolerance, const char* what, std::size_t at) {
    if (!(std::abs(got - want) <= tolerance)) {
        throw std::runtime_error(std::string(what) + " at " + std::to_string(at) + ": " + std::to_string(got) + ", expected " +
                                 std::to_string(want));
    }
}
// `ulps` BF16 steps at the larger of the value and `floor`.
double steps(double value, double ulps, double floor = 1e-6) { return ulps * std::ldexp(std::max(std::abs(value), floor), -7); }

std::vector<std::uint16_t> columns(std::mt19937& random, std::size_t count, float deviation) {
    std::normal_distribution<float> normal(0.F, deviation);
    std::vector<std::uint16_t> out(count);
    for (auto& v : out) { v = to_bf16(normal(random)); }
    return out;
}

// The BF16 value nearest to an exact one in BF16's normal range, ties to even.
double nearest_bf16(double value) {
    int e;
    const double m = std::frexp(value, &e);
    return std::ldexp(std::nearbyint(std::ldexp(m, 8)), e - 8);
}

// Padding, the query scale, and the keys a lane's query sees: stored in pages or in a ring, then the call's own.
void lossless_rows(std::mt19937& random) {
    constexpr int T = 5, P = 256;
    const auto x      = columns(random, std::size_t{Q} * T, 3.F);
    const float scale = std::bit_cast<float>(0x3f9d70a4U);
    Device<std::uint16_t> dx(x), padded(std::vector<std::uint16_t>(x.size() * 2, kGuard)), back(std::vector<std::uint16_t>(x.size(), kGuard));
    Tensor tp(padded.data(), DType::BF16, {P, kTargetQueryHeads, T}), tb(back.data(), DType::BF16, {Q, T});
    tk::lossless_pad_scale(Tensor(dx.data(), DType::BF16, {Q, T}), scale, tp, nullptr);
    tk::lossless_unpad(tp, tb, nullptr);
    const auto wide = padded.read(), narrow = back.read();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::size_t at = i / D * P + i % D;
        near(from_bf16(wide[at]), nearest_bf16(from_bf16(x[i]) * scale), 0, "scaled query", i);
        near(wide[at + D], 0, 0, "padding", i);
        near(narrow[i], wide[at], 0, "unpadded", i);
    }

    constexpr int kRows = 400;
    const auto k = columns(random, std::size_t{KV} * kRows, 1.F), v = columns(random, std::size_t{KV} * kRows, 1.F);
    const auto own_k = columns(random, std::size_t{KV} * T, 1.F), own_v = columns(random, std::size_t{KV} * T, 1.F);
    Device<std::uint16_t> dk(k), dv(v), dok(own_k), dov(own_v);
    const std::vector<int> pages{4, 1, 3};
    Device<int> table(pages);
    for (const bool paged : {true, false}) {
        // Positions 10..149 of 64-row pages, or 250..389 of a 160-row ring that starts at row 200.
        tk::KeySource from{.key = dk.data(), .value = dv.data()};
        from.table    = paged ? table.data() : nullptr;
        from.lane_row = 200;
        from.unit     = paged ? 64 : 160;
        from.first    = paged ? 10 : 250;
        from.count    = 140;
        const int n   = from.count + T;
        Device<std::uint16_t> ko(std::vector<std::uint16_t>(std::size_t{P} * 2 * (n + 1), kGuard)), vo(std::vector<std::uint16_t>(std::size_t{P} * 2 * n, kGuard));
        Tensor tk_out(ko.data(), DType::BF16, {P, 2, n}), tv_out(vo.data(), DType::BF16, {P, 2, n});
        tk::lossless_gather_keys(from, Tensor(dok.data(), DType::BF16, {KV, T}), Tensor(dov.data(), DType::BF16, {KV, T}), tk_out, tv_out, nullptr);
        const auto gk = ko.read(), gv = vo.read();
        for (int j = 0; j < n; ++j) {
            const int p            = from.first + j;
            const bool stored      = j < from.count;
            const std::size_t row  = !stored ? j - from.count : paged ? pages[p / 64] * 64 + p % 64 : 200 + p % 160;
            for (int i = 0; i < KV; ++i) {
                const std::size_t at = (std::size_t{2} * j + i / D) * P + i % D;
                near(gk[at], (stored ? k : own_k)[row * KV + i], 0, "gathered key", at);
                near(gv[at], (stored ? v : own_v)[row * KV + i], 0, "gathered value", at);
                near(gk[at + D] | gv[at + D], 0, 0, "gathered padding", at);
            }
        }
        near(gk[std::size_t{P} * 2 * n], kGuard, 0, "gathered guard", 0);
    }
}

void embedding(std::mt19937& random) {
    constexpr int rows = 32, k = H;
    constexpr float multiplier = 0.0625F;
    constexpr std::array<double, 8> e2m1 = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    // Random codes and scales in the stored grouping: 16 rows x 16 values in 144 bytes.
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(rows) * (k / 16) * 9);
    for (auto& b : packed) { b = static_cast<std::uint8_t>(random()); }
    for (std::size_t unit = 0; unit < packed.size(); unit += 144) {
        for (int r = 0; r < 16; ++r) { packed[unit + 128 + r] = static_cast<std::uint8_t>(0x20 + random() % 0x30); }
    }
    const auto value = [&](int row, int col) {
        const auto* unit = packed.data() + (static_cast<std::size_t>(row / 16) * (k / 16) + col / 16) * 144;
        const int r = row % 16, c = col % 16;
        const int byte  = (c / 4) * 32 + (r % 8) * 4 + c % 4; // quads of columns, eight rows each
        const int code  = (unit[byte] >> (r < 8 ? 0 : 4)) & 15;
        const int scale = unit[128 + r];
        const double s  = std::ldexp(1.0 + (scale & 7) / 8.0, (scale >> 3) - 7);
        return (code & 8 ? -1 : 1) * e2m1[code & 7] * s;
    };
    const std::vector<int> ids{7, 24, 0, 31, 16};
    Device<std::uint8_t> d_packed(packed);
    Device<int> d_ids(ids);
    Device<std::uint16_t> d_out(std::vector<std::uint16_t>((ids.size() + 1) * H, kGuard));
    Weight w{};
    w.qtype             = QType::NVFP4_MUL;
    w.layout            = QuantLayout::Rg16;
    w.qdata             = d_packed.data();
    w.n                 = rows;
    w.k                 = k;
    w.weight_multiplier = multiplier;
    Tensor out(d_out.data(), DType::BF16, {H, static_cast<int>(ids.size())});
    tk::embedding(d_ids.data(), w, out, nullptr);
    const auto got = d_out.read();
    for (std::size_t i = 0; i < ids.size() * H; ++i) { // a product of few bits: exact up to one rounding
        const double want = value(ids[i / H], static_cast<int>(i % H)) * multiplier;
        near(from_bf16(got[i]), from_bf16(to_bf16(static_cast<float>(want))), 0, "embedding", i);
    }
    for (std::size_t i = ids.size() * H; i < got.size(); ++i) { near(got[i], kGuard, 0, "embedding guard", i); }

    // The lossless row: one rounding, with multipliers whose products lie beside a tie that binary32 would reach first.
    for (const float m : {multiplier, std::bit_cast<float>(0x3d808000U), std::bit_cast<float>(0x3d808001U), std::bit_cast<float>(0x3d807fffU)}) {
        w.weight_multiplier = m;
        tk::lossless_embedding(d_ids.data(), w, out, nullptr);
        const auto exact = d_out.read();
        for (std::size_t i = 0; i < ids.size() * H; ++i) {
            near(from_bf16(exact[i]), nearest_bf16(value(ids[i / H], static_cast<int>(i % H)) * m), 0, "lossless embedding", i);
        }
    }
}

void scale_free_rms(std::mt19937& random) {
    constexpr int T = 5;
    const auto x = columns(random, static_cast<std::size_t>(H) * T, 0.02F);
    Device<std::uint16_t> in(x), out(std::vector<std::uint16_t>(x.size(), kGuard));
    Tensor result(out.data(), DType::BF16, {H, T});
    tk::scale_free_rms(Tensor(in.data(), DType::BF16, {H, T}), result, 1e-6F, nullptr);
    const auto got = out.read();
    for (int t = 0; t < T; ++t) {
        double sum = 0;
        for (int i = 0; i < H; ++i) { sum += std::pow(from_bf16(x[t * H + i]), 2); }
        const double inverse = 1 / std::sqrt(sum / H + 1e-6F);
        for (int i = 0; i < H; ++i) {
            const double want = from_bf16(x[t * H + i]) * inverse;
            near(from_bf16(got[t * H + i]), want, steps(want, 1), "scale-free norm", static_cast<std::size_t>(t * H + i));
        }
    }
}

std::vector<std::uint16_t> rope_table(Device<int>& positions, const std::vector<int>& host, float theta) {
    Device<std::uint16_t> table(std::vector<std::uint16_t>(host.size() * D, kGuard));
    Tensor out(table.data(), DType::BF16, {D, static_cast<int>(host.size())});
    tk::prepare_rope_at(out, positions.data(), theta, nullptr);
    const auto got = table.read();
    for (std::size_t t = 0; t < host.size(); ++t) {
        for (int c = 0; c < D / 2; ++c) {
            // The model forms the angle in FP32, so its error grows with the position.
            const double angle = host[t] * std::pow(static_cast<double>(theta), -2.0 * c / D);
            const double slack = 0.0025 + angle * 5e-7;
            near(from_bf16(got[t * D + c]), std::cos(angle), slack, "rotary cosine", t * D + c);
            near(from_bf16(got[t * D + D / 2 + c]), std::sin(angle), slack, "rotary sine", t * D + c);
        }
    }
    return got;
}

// INT8-G64 rows: each group's scale is fp16(largest / 127), and every value's code is the nearest to it. The keys are the plain
// route's.
void int8_rows(std::mt19937& random) {
    const std::vector<int> positions{0, 5, 4096}, rows{6, 0, 3};
    constexpr int T = 3, kRows = 8, kGroup = 64, kScales = KV / kGroup;
    Device<int> d_positions(positions), d_rows(rows);
    const auto trig = rope_table(d_positions, positions, 500000.F);
    auto packed     = columns(random, static_cast<std::size_t>(QKVG) * T, 1.5F);
    std::fill_n(packed.begin() + Q + KV, kGroup, std::uint16_t{0}); // a group of zeros
    Device<std::uint16_t> d_trig(trig), d_packed(packed), q(std::vector<std::uint16_t>(static_cast<std::size_t>(Q) * T));
    Device<std::uint16_t> k(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * kRows)), v(std::vector<std::uint16_t>(k.read().size()));
    const std::vector<std::int8_t> guard(static_cast<std::size_t>(KV) * kRows, 99);
    Device<std::int8_t> kc(guard), vc(guard);
    Device<std::uint16_t> ks(std::vector<std::uint16_t>(static_cast<std::size_t>(kScales) * kRows, kGuard)),
        vs(std::vector<std::uint16_t>(static_cast<std::size_t>(kScales) * kRows, kGuard));
    const Tensor in(d_packed.data(), DType::BF16, {QKVG, T}), table(d_trig.data(), DType::BF16, {D, T});
    Tensor query(q.data(), DType::BF16, {Q, T});
    tk::qkv_rows(in, table, query, {k.data(), v.data(), d_rows.data()}, 1e-5F, 5.0990195F, false, nullptr);
    const auto plain_query = q.read(), plain_key = k.read();
    tk::qkv_rows(in, table, query, {reinterpret_cast<std::uint16_t*>(kc.data()), reinterpret_cast<std::uint16_t*>(vc.data()), d_rows.data(),
                                    ks.data(), vs.data()}, 1e-5F, 5.0990195F, false, nullptr);
    const auto query_again = q.read();
    for (std::size_t i = 0; i < plain_query.size(); ++i) { near(query_again[i], plain_query[i], 0, "a query beside int8 rows", i); }
    const auto check = [&](const std::vector<std::int8_t>& codes, const std::vector<std::uint16_t>& scales, const auto& value, const char* name) {
        std::vector<bool> written(kRows);
        for (int t = 0; t < T; ++t) {
            const int row = rows[static_cast<std::size_t>(t)];
            written[static_cast<std::size_t>(row)] = true;
            for (int g = 0; g < kScales; ++g) {
                double top = 0;
                for (int i = 0; i < kGroup; ++i) { top = std::max(top, std::abs(value(t, row, g * kGroup + i))); }
                const double scale = from_fp16(scales[static_cast<std::size_t>(row) * kScales + g]);
                near(scale, top / 127, top / 127 * std::ldexp(1.0, -11) * 1.001 + std::ldexp(1.0, -25), name, static_cast<std::size_t>(g));
                for (int i = 0; i < kGroup; ++i) {
                    const double want = value(t, row, g * kGroup + i);
                    const int code    = codes[static_cast<std::size_t>(row) * KV + g * kGroup + i];
                    // The scale's own rounding may leave the largest value past code 127.
                    near(code * scale, want, 0.5001 * scale + top * std::ldexp(1.0, -11), name, static_cast<std::size_t>(g * kGroup + i));
                    near(std::min(std::abs(code), 127), std::abs(code), 0, name, static_cast<std::size_t>(i));
                }
            }
        }
        for (std::size_t i = 0; i < codes.size(); ++i) {
            if (!written[i / KV]) { near(codes[i], 99, 0, "a coded row of no call", i); }
        }
        for (std::size_t i = 0; i < scales.size(); ++i) {
            if (!written[i / kScales]) { near(scales[i], kGuard, 0, "a scale row of no call", i); }
        }
    };
    check(kc.read(), ks.read(), [&](int, int row, int i) { return static_cast<double>(from_bf16(plain_key[static_cast<std::size_t>(row) * KV + i])); },
          "an int8 key");
    check(vc.read(), vs.read(), [&](int t, int, int i) { return static_cast<double>(from_bf16(packed[static_cast<std::size_t>(t) * QKVG + Q + KV + i])); },
          "an int8 value");
}

// The rotated codecs' stored rows, bit for bit what the host encoder makes of the plain route's; every row of no call untouched.
void rotated_rows(std::mt19937& random) {
    using ops::inkling2::KvCodec;
    constexpr int T = 96, kRows = 131;
    std::vector<int> rows(T);
    for (int t = 0; t < T; ++t) { rows[static_cast<std::size_t>(t)] = t == 17 ? -1 : (t * 29 + 5) % kRows; }
    auto packed = columns(random, static_cast<std::size_t>(QKVG) * T, 1.5F);
    std::fill_n(packed.begin() + static_cast<std::ptrdiff_t>(5) * QKVG + Q, 2 * KV, std::uint16_t{0}); // a zero row
    for (int i = 0; i < D; ++i) { // equal magnitudes: the patterns' distances tie
        packed[static_cast<std::size_t>(6) * QKVG + Q + KV + static_cast<std::size_t>(i)] = i % 3 == 0 ? 0xBF80 : 0x3F80;
    }
    std::vector<int> plain_rows(T);
    for (int t = 0; t < T; ++t) { plain_rows[static_cast<std::size_t>(t)] = t; }
    Device<std::uint16_t> d_packed(packed), trig(std::vector<std::uint16_t>(static_cast<std::size_t>(D) * T));
    Device<int> d_rows(rows), d_plain(plain_rows);
    Device<std::uint16_t> q(std::vector<std::uint16_t>(static_cast<std::size_t>(Q) * T)), k(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * T)),
        v(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * T));
    const Tensor in(d_packed.data(), DType::BF16, {QKVG, T});
    Tensor query(q.data(), DType::BF16, {Q, T});
    tk::qkv_rows(in, Tensor(trig.data(), DType::BF16, {D, T}), query, {k.data(), v.data(), d_plain.data()}, 1e-5F, 5.0990195F, false, nullptr);
    const auto keys = k.read(), values = v.read();
    {
        constexpr KvCodec codec     = KvCodec::Q4KeyVq2V;
        constexpr int kHeads        = static_cast<int>(kTargetKvHeads);
        const std::size_t key_bytes = 64, value_bytes = 32;
        Device<std::uint8_t> kc(std::vector<std::uint8_t>(key_bytes * kHeads * kRows, 0x5A)), vc(std::vector<std::uint8_t>(value_bytes * kHeads * kRows, 0x5A));
        Device<std::uint16_t> ks(std::vector<std::uint16_t>(kHeads * kRows, kGuard)), vs(std::vector<std::uint16_t>(kHeads * kRows, kGuard));
        tk::coded_rows(codec, in, query, {reinterpret_cast<std::uint16_t*>(kc.data()), reinterpret_cast<std::uint16_t*>(vc.data()), d_rows.data(), ks.data(), vs.data()},
                       1e-5F, 5.0990195F, {}, nullptr);
        std::vector<std::uint8_t> want_k(key_bytes * kHeads * kRows, 0x5A), want_v(value_bytes * kHeads * kRows, 0x5A);
        std::vector<std::uint16_t> want_ks(kHeads * kRows, kGuard), want_vs(kHeads * kRows, kGuard);
        for (int t = 0; t < T; ++t) {
            if (rows[static_cast<std::size_t>(t)] < 0) { continue; }
            for (int h = 0; h < kHeads; ++h) {
                const std::size_t from = (static_cast<std::size_t>(t) * kHeads + h) * D, to = static_cast<std::size_t>(rows[static_cast<std::size_t>(t)]) * kHeads + h;
                float x[D], y[D];
                for (int i = 0; i < D; ++i) { x[i] = from_bf16(keys[from + static_cast<std::size_t>(i)]); }
                test::vq::rotated_encode(false, x, &want_k[to * key_bytes], reinterpret_cast<std::uint8_t*>(&want_ks[to]), y);
                for (int i = 0; i < D; ++i) { x[i] = static_cast<float>(from_fp16(values[from + static_cast<std::size_t>(i)])); }
                test::vq::rotated_encode(true, x, &want_v[to * value_bytes], reinterpret_cast<std::uint8_t*>(&want_vs[to]), y);
            }
        }
        const auto equal = [](const auto& got, const auto& want, const char* what) {
            for (std::size_t i = 0; i < want.size(); ++i) { near(got[i], want[i], 0, what, i); }
        };
        equal(kc.read(), want_k, "a rotated key's code"), equal(vc.read(), want_v, "a rotated value's code");
        equal(ks.read(), want_ks, "a rotated key's scale"), equal(vs.read(), want_vs, "a rotated value's scale");
    }
}

void qkv_rows(std::mt19937& random) {
    const std::vector<int> positions{0, 1, 63, 2047, 4096}, rows{9, 0, 4, 11, 2};
    constexpr int T = 5, kRows = 13;
    constexpr float eps = 1e-5F, q_scale = 5.0990195F;
    Device<int> d_positions(positions), d_rows(rows);
    const auto trig   = rope_table(d_positions, positions, 500000.F);
    const auto packed = columns(random, static_cast<std::size_t>(QKVG) * T, 1.5F);
    Device<std::uint16_t> d_trig(trig), d_packed(packed);
    for (const bool local : {false, true}) {
        for (const bool scattered : {false, true}) {
            Device<std::uint16_t> q(std::vector<std::uint16_t>(static_cast<std::size_t>(Q) * T, kGuard));
            Device<std::uint16_t> k(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * kRows, kGuard));
            Device<std::uint16_t> v(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * kRows, kGuard));
            Tensor query(q.data(), DType::BF16, {Q, T});
            tk::qkv_rows(Tensor(d_packed.data(), DType::BF16, {QKVG, T}), Tensor(d_trig.data(), DType::BF16, {D, T}), query,
                         {k.data(), v.data(), scattered ? d_rows.data() : nullptr}, eps, q_scale, local, nullptr);
            const auto gq = q.read(), gk = k.read(), gv = v.read();
            std::vector<bool> written(kRows);
            for (int t = 0; t < T; ++t) {
                const int row = scattered ? rows[static_cast<std::size_t>(t)] : t;
                written[static_cast<std::size_t>(row)] = true;
                for (int head = 0; head < static_cast<int>(kTargetQueryHeads + kTargetKvHeads); ++head) {
                    const bool is_query = head < static_cast<int>(kTargetQueryHeads);
                    const auto* x       = packed.data() + static_cast<std::size_t>(t) * QKVG + head * D;
                    double sum = 0;
                    for (int i = 0; i < D; ++i) { sum += std::pow(from_bf16(x[i]), 2); }
                    const double gain = (is_query ? q_scale : 1.0) / std::sqrt(sum / D + eps);
                    for (int i = 0; i < D; ++i) {
                        double want = from_bf16(x[i]) * gain, size = std::abs(want);
                        if (local) {
                            const int c        = i % (D / 2);
                            const double other = from_bf16(x[i ^ (D / 2)]) * gain * (i < D / 2 ? -1 : 1);
                            const double cosine = from_bf16(trig[t * D + c]), sine = from_bf16(trig[t * D + D / 2 + c]);
                            size = std::abs(want * cosine) + std::abs(other * sine);
                            want = want * cosine + other * sine;
                        }
                        const double got = is_query ? from_bf16(gq[static_cast<std::size_t>(t) * Q + head * D + i])
                                                    : from_bf16(gk[static_cast<std::size_t>(row) * KV +
                                                                   (head - static_cast<int>(kTargetQueryHeads)) * D + i]);
                        near(got, want, steps(size, 2.5), is_query ? "query" : "key", static_cast<std::size_t>(head * D + i));
                    }
                }
                for (int i = 0; i < KV; ++i) { // BF16 into FP16: exact where it fits eleven bits
                    const double want = from_bf16(packed[static_cast<std::size_t>(t) * QKVG + Q + KV + i]);
                    near(from_fp16(gv[static_cast<std::size_t>(row) * KV + i]), want, 3.0e-8, "value", static_cast<std::size_t>(i));
                }
            }
            for (std::size_t i = 0; i < gk.size(); ++i) {
                if (!written[i / KV]) {
                    near(gk[i], kGuard, 0, "a key row of no call", i);
                    near(gv[i], kGuard, 0, "a value row of no call", i);
                }
            }
        }
    }
}

void store_rows(std::mt19937& random) {
    constexpr int T = 70, kRows = 200;
    std::vector<int> rows(kRows);
    for (int i = 0; i < kRows; ++i) { rows[static_cast<std::size_t>(i)] = i; }
    std::ranges::shuffle(rows, random);
    rows.resize(T);
    const auto key = columns(random, static_cast<std::size_t>(KV) * T, 1.F), value = columns(random, key.size(), 1.F);
    Device<int> d_rows(rows);
    Device<std::uint16_t> k(key), v(value), kp(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * kRows, kGuard)),
        vp(std::vector<std::uint16_t>(static_cast<std::size_t>(KV) * kRows, kGuard));
    tk::store_rows(Tensor(k.data(), DType::BF16, {KV, T}), Tensor(v.data(), DType::BF16, {KV, T}), d_rows.data(), kp.data(),
                   vp.data(), nullptr);
    std::vector<std::uint16_t> want_k(static_cast<std::size_t>(KV) * kRows, kGuard), want_v = want_k;
    for (int t = 0; t < T; ++t) {
        std::copy_n(key.data() + t * KV, KV, want_k.data() + rows[static_cast<std::size_t>(t)] * KV);
        std::copy_n(value.data() + t * KV, KV, want_v.data() + rows[static_cast<std::size_t>(t)] * KV);
    }
    if (kp.read() != want_k || vp.read() != want_v) { throw std::runtime_error("store_rows wrote other rows or bytes"); }
}

void swiglu_add_softcap(std::mt19937& random) {
    constexpr int T = 3;
    const auto packed = columns(random, static_cast<std::size_t>(2 * I) * T, 4.F);
    Device<std::uint16_t> in(packed), out(std::vector<std::uint16_t>(static_cast<std::size_t>(I) * T, kGuard));
    Tensor result(out.data(), DType::BF16, {I, T});
    tk::swiglu(Tensor(in.data(), DType::BF16, {2 * I, T}), result, nullptr);
    const auto got = out.read();
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < I; ++i) {
            const double gate = from_bf16(packed[static_cast<std::size_t>(t) * 2 * I + i]);
            const double want = gate / (1 + std::exp(-gate)) * from_bf16(packed[static_cast<std::size_t>(t) * 2 * I + I + i]);
            near(from_bf16(got[static_cast<std::size_t>(t) * I + i]), want, steps(want, 1.5), "SwiGLU", static_cast<std::size_t>(i));
        }
    }
    const auto a = columns(random, static_cast<std::size_t>(H) * T, 1.F), b = columns(random, a.size(), 0.1F);
    Device<std::uint16_t> x(a), y(b);
    Tensor sum(x.data(), DType::BF16, {H, T});
    tk::add(sum, Tensor(y.data(), DType::BF16, {H, T}), nullptr);
    const auto added = x.read();
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float want = static_cast<float>(from_bf16(a[i])) + static_cast<float>(from_bf16(b[i]));
        near(added[i], to_bf16(want), 0, "the sum's bits", i);
    }
    constexpr int kValues = 10001;
    constexpr double multiplier = 0.19611613513818404, cap = 20;
    std::vector<float> logits(kValues);
    for (int i = 0; i < kValues; ++i) { logits[static_cast<std::size_t>(i)] = static_cast<float>(i - 5000) * 0.1F; }
    Device<float> d_logits(logits);
    Tensor capped(d_logits.data(), DType::FP32, {kValues, 1});
    tk::softcap_fp32(capped, static_cast<float>(multiplier), static_cast<float>(cap), false, nullptr);
    const auto soft = d_logits.read();
    for (int i = 0; i < kValues; ++i) {
        const double want = cap * std::tanh(static_cast<double>(logits[static_cast<std::size_t>(i)]) * multiplier / cap);
        near(soft[static_cast<std::size_t>(i)], want, 1e-6 * std::abs(want) + 1e-7, "softcap", static_cast<std::size_t>(i));
    }
}

// The capped logits are softcap_fp32's bits, and a column's winner is its best token in play, the lowest id among equals.
void softcap_winners(std::mt19937& random) {
    constexpr int V = 202048, T = 5;
    const ops::HeadCap cap{0.19611613513818404F, 20.F, false};
    std::normal_distribution<float> normal(0.F, 30.F);
    std::vector<float> logits(static_cast<std::size_t>(V) * T);
    for (float& v : logits) { v = normal(random); }
    std::array<int, T> best{7, 4095, 4096, 202047, 100000};
    for (int t = 0; t < T; ++t) { logits[static_cast<std::size_t>(t) * V + best[static_cast<std::size_t>(t)]] = 200.F; }
    logits[4 * static_cast<std::size_t>(V) + 150000] = 200.F; // an equal of the last column's, later
    std::vector<ops::HeadColumn> asked(T);
    asked[1].excluded[0] = best[1];
    asked[2].stored      = 0; // stored all the same
    Device<float> d_logits(logits), d_plain(logits);
    Device<ops::HeadColumn> d_asked(asked);
    Device<ops::HeadWinner> d_winners{std::vector<ops::HeadWinner>(T)};
    Tensor capped(d_logits.data(), DType::FP32, {V, T}), plain(d_plain.data(), DType::FP32, {V, T});
    tk::softcap_fp32(plain, cap.multiplier, cap.cap, false, nullptr);
    Device<std::uint8_t> scratch(std::vector<std::uint8_t>(tk::softcap_winners_workspace_bytes(V, T)));
    WorkspaceArena arena(DeviceSpan{scratch.data(), tk::softcap_winners_workspace_bytes(V, T)});
    tk::softcap_winners(capped, cap, d_asked.data(), d_winners.data(), arena, nullptr);
    const auto want = d_plain.read(), got = d_logits.read();
    if (std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) != 0) { throw std::runtime_error("softcap_winners: other logits than softcap_fp32's"); }
    const auto winners = d_winners.read();
    for (int t = 0; t < T; ++t) {
        int expected = -1;
        for (int i = 0; i < V; ++i) {
            if (t == 1 && i == best[1]) { continue; }
            if (expected < 0 || want[static_cast<std::size_t>(t) * V + i] > want[static_cast<std::size_t>(t) * V + expected]) { expected = i; }
        }
        const auto& w = winners[static_cast<std::size_t>(t)];
        if (w.token != expected || w.score != want[static_cast<std::size_t>(t) * V + expected]) { throw std::runtime_error("softcap_winners: column " + std::to_string(t) + " has another winner"); }
    }
}

} // namespace

int main() {
    int devices       = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 random(20261219);
        embedding(random);
        lossless_rows(random);
        scale_free_rms(random);
        qkv_rows(random);
        int8_rows(random);
        rotated_rows(random);
        store_rows(random);
        swiglu_add_softcap(random);
        softcap_winners(random);
        std::cout << "OK Muse text kernels\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
