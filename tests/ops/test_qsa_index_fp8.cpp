// Independent per-row oracles for the four FP8 index preparation kernels.
// No production conversion helpers. Compare every code and every FP32 bit,
// including signed zeros and all cache slots the operation must leave alone.
#include "ops/op_family.h"
#include "infernix/ops/qsa_index_fp8.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ops = infernix::ops;
namespace t   = infernix::test;
using infernix::DType;
using infernix::Tensor;
using Word = std::uint16_t;
using Byte = std::uint8_t;
using Bits = std::uint32_t;
using t::bf16_to_f32;
using t::f32_to_bf16;

constexpr int D = 128, H = 4, Pages = 3, Slots = 64 * Pages;

// Exact lattice spacing in the binade, including E4M3 subnormals.
// A rounded significand of 16 naturally carries into the next exponent.
Byte nearest(double v) {
    const double a = std::abs(v);
    if (a == 0) { return std::signbit(v) ? 128 : 0; }
    int e = 0;
    std::frexp(a, &e);
    e               = std::max(-6, e - 1);
    const int units = static_cast<int>(std::nearbyint(std::ldexp(a, 3 - e)));
    return static_cast<Byte>((std::signbit(v) ? 128 : 0) | ((e + 6) * 8 + units));
}

// Find the smallest admissible power by comparing exact FP64 products.
float oracle(const Word* x, Byte* dest) {
    double peak = 0.0;
    for (int d = 0; d < D; ++d) {
        peak = std::max(peak, std::abs(static_cast<double>(bf16_to_f32(x[d]))));
    }
    double s = 0;
    if (peak > 0) {
        s = 0x1p-126;
        while (448 * s < peak) { s *= 2; }
    }
    for (int d = 0; d < D; ++d) {
        const double v = bf16_to_f32(x[d]);
        dest[d]        = nearest(s ? v / s : v);
    }
    return static_cast<float>(s);
}

template <typename T>
void compare(const void* device, const std::vector<T>& expected, const std::string& label) {
    const auto actual = t::from_device<T>(device, expected.size());
    const auto it     = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (it.first != expected.end()) {
        throw std::runtime_error(label + " at " + std::to_string(it.first - expected.begin()) +
                                 " expected " + std::to_string(*it.first) + " got " +
                                 std::to_string(*it.second));
    }
}

struct Projection {
    int columns, pitch, offset;
    std::vector<Word> data;

    Projection(int count, int width, bool merged)
        : columns(count), pitch(merged ? D + H : width), offset(merged && width == H ? D : 0),
          data(columns * pitch, 0x7fc0) {}

    Word* row(int i) { return data.data() + i * pitch + offset; }

    Tensor view(void* p, int width) const {
        return Tensor(p, DType::BF16, {pitch, columns}).slice(0, offset, width);
    }
};

void query(int columns, bool weighted, bool merged) {
    const int rows = H * columns;
    Projection weights(columns, H, merged);
    std::vector<Word> input(rows * D);
    std::vector<Byte> expected(rows * D);
    std::vector<Bits> factors(rows);
    for (int r = 0; r < rows; ++r) {
        Word* x = input.data() + r * D;
        // T=8160 visits all 32640 possible finite maxima. Every group mixes
        // signs, scales and magnitudes, with its largest value moving lanes.
        constexpr Word peaks[] = {0, 1, 0x43e0, 0x43e1};
        const int peak         = columns == 8160 ? r : peaks[r % 4];
        for (int d = 0; d < D; ++d) {
            const int delta = ((d + 13 * r) % D) * 17;
            x[d]            = static_cast<Word>(std::max(0, peak - delta) | (((d + r) & 1) << 15));
        }
        if (peak == 0x43e0) {
            x[0] = f32_to_bf16(448);
            x[1] = f32_to_bf16(1.0625F);
            x[2] = f32_to_bf16(-1.1875F);
            x[3] = f32_to_bf16(-0x1p-10F);
            x[4] = f32_to_bf16(0x1.8p-9F);
        }
        const float s             = oracle(x, expected.data() + r * D);
        constexpr float w[]       = {-1.375F, 0.625F, -0.0F, -0.8125F, 1.5F};
        weights.row(r / H)[r % H] = f32_to_bf16(w[r % 5]);
        const float scaled        = static_cast<float>(static_cast<double>(w[r % 5]) * s);
        const float multiplier    = static_cast<float>(1 / std::sqrt(512.0));
        factors[r]                = std::bit_cast<Bits>(
            weighted ? static_cast<float>(static_cast<double>(scaled) * multiplier) : s);
    }
    auto q = t::to_device(input), w = t::to_device(weights.data);
    t::GuardedDeviceBuffer out(expected.size()), f(factors.size() * sizeof(Bits));
    Tensor codes(out.data(), DType::FP8_E4M3FN, {D, H, columns}),
        result(f.data(), DType::FP32, {H, columns});
    const Tensor in(q.p, DType::BF16, {D, H, columns}), heads = weights.view(w.p, H);
    const auto launch = [&](cudaStream_t stream) {
        ops::qsa_index_query_fp8(in, weighted ? &heads : nullptr, codes, result, stream);
    };
    launch(nullptr);
    t::cuda_synchronize();
    const std::string tag =
        "query T=" + std::to_string(columns) + (weighted ? " weighted" : " raw");
    compare(out.data(), expected, tag + " codes");
    compare(f.data(), factors, tag + " factors");
    if (columns == 16) {
        out.fill(0xff);
        f.fill(0xff);
        cudaStream_t stream = nullptr;
        t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "query stream");
        {
            infernix::DecodeGraphDefinition def;
            infernix::DecodeGraphExecutable exec;
            def.capture(stream, [&] { launch(stream); });
            exec.instantiate(def);
            exec.launch(stream);
            t::cuda_synchronize(stream);
        }
        t::cuda_check(cudaStreamDestroy(stream), "destroy query stream");
        compare(out.data(), expected, tag + " graph codes");
        compare(f.data(), factors, tag + " graph factors");
    }
    compare(q.p, input, tag + " input");
    compare(w.p, weights.data, tag + " weights");
    if (out.verify_guards(tag) || f.verify_guards(tag)) { throw std::runtime_error(tag); }
}

// FP64 two-pass affine LayerNorm, followed by the represented BF16 boundary
// before the exact codec. Dyadic fixtures have exact FP32 means and variances.
// Include the constant row and a row whose variance is smaller than epsilon.
void norm_row(Word* x, const std::vector<Word>& weight, const std::vector<Word>& bias) {
    double mean = 0, var = 0;
    for (int d = 0; d < D; ++d) { mean += bf16_to_f32(x[d]); }
    mean /= D;
    for (int d = 0; d < D; ++d) {
        const double v = bf16_to_f32(x[d]) - mean;
        var += v * v;
    }
    const double denom = std::sqrt(var / D + 1e-6);
    for (int d = 0; d < D; ++d) {
        const double y =
            (bf16_to_f32(x[d]) - mean) / denom * bf16_to_f32(weight[d]) + bf16_to_f32(bias[d]);
        x[d] = f32_to_bf16(static_cast<float>(y));
    }
}

void key(int columns, bool normalized, bool merged) {
    Projection input(columns, D, merged);
    std::vector<Word> weight(D), bias(D);
    for (int d = 0; d < D; ++d) {
        weight[d] = f32_to_bf16(.75F + (d % 7) / 16.0F);
        bias[d]   = f32_to_bf16((d % 11 - 5) / 64.0F);
    }
    for (int col = 0; col < columns; ++col) {
        constexpr float amp[] = {1, 0x1p-10F, .25F, 4, 0};
        for (int d = 0; d < D; ++d) {
            const float v =
                amp[col % 5] * (.5F + (d % 2 ? 1 : -1) * (1 + (d / 2 + col) % 8) / 8.0F);
            input.row(col)[d] = f32_to_bf16(v);
        }
        if (!normalized && col % 5 == 1) { input.row(col)[D - 1] = 0xff7f; }
    }
    auto dx = t::to_device(input.data), dw = t::to_device(weight), db = t::to_device(bias);
    std::vector<int> map(columns, -1);
    auto dm = t::to_device(map);
    t::GuardedDeviceBuffer out(Slots * D), f(Slots * sizeof(Bits));
    Tensor codes(out.data(), DType::FP8_E4M3FN, {D, 64, 1, Pages}),
        scales(f.data(), DType::FP32, {1, 64, 1, Pages});
    const Tensor x = input.view(dx.p, D), slots(dm.p, DType::I32, {columns});
    const ops::QsaIndexKeyNorm norm{Tensor(dw.p, DType::BF16, {D}), Tensor(db.p, DType::BF16, {D})};
    const auto launch = [&](cudaStream_t stream) {
        ops::qsa_index_key_fp8(x, normalized ? &norm : nullptr, slots, codes, scales, stream);
    };
    const std::string tag = "key T=" + std::to_string(columns) + (normalized ? " norm" : " raw");
    const auto verify = [&](int pass, cudaStream_t stream, infernix::DecodeGraphExecutable* exec) {
        std::vector<Byte> expected(Slots * D, 0xa5);
        std::vector<Bits> factors(Slots, 0xa5a5a5a5U);
        for (int i = 0; i < columns; ++i) {
            const int slot = (63 + i + pass * 64) % Slots;
            map[i]         = (i + pass) % 7 == 3 ? -1 : slot;
            if (map[i] < 0) { continue; }
            std::array<Word, D> row;
            std::copy_n(input.row(i), D, row.begin());
            if (normalized) { norm_row(row.data(), weight, bias); }
            factors[slot] = std::bit_cast<Bits>(oracle(row.data(), expected.data() + slot * D));
        }
        out.fill(0xa5);
        f.fill(0xa5);
        dm.copy_from_host(map.data(), dm.bytes);
        if (exec) {
            exec->launch(stream);
        } else {
            launch(stream);
        }
        t::cuda_synchronize(stream);
        compare(out.data(), expected, tag + " codes");
        compare(f.data(), factors, tag + " scales");
        compare(dx.p, input.data, tag + " input");
        compare(dw.p, weight, tag + " norm weight");
        compare(db.p, bias, tag + " norm bias");
        compare(dm.p, map, tag + " slots");
        if (out.verify_guards(tag) || f.verify_guards(tag)) { throw std::runtime_error(tag); }
    };
    verify(0, nullptr, nullptr);
    if (columns == 129) {
        cudaStream_t stream = nullptr;
        t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "key stream");
        {
            infernix::DecodeGraphDefinition def;
            infernix::DecodeGraphExecutable exec;
            def.capture(stream, [&] { launch(stream); });
            exec.instantiate(def);
            verify(1, stream, &exec);
            verify(2, stream, &exec);
        }
        t::cuda_check(cudaStreamDestroy(stream), "destroy key stream");
    }
}

template <class Call>
void must_reject(Call call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid FP8 indexer geometry accepted");
}

void check_host() {
    if (nearest(-0.0) != 128 || nearest(0x1p-10) != 0 || nearest(-0x1.8p-9) != 130 ||
        nearest(1.0625) != 56 || nearest(-448) != 254) {
        throw std::runtime_error("FP8 oracle anchors");
    }
    alignas(16) Word p[D * H * 2] = {};
    Tensor q(p, DType::BF16, {D, H, 2}), codes(p, DType::FP8_E4M3FN, {D, H, 2});
    Tensor factors(p, DType::FP32, {H, 2}), heads(p, DType::BF16, {H, 2});
    heads.nb[1] = 2 * (D + 1);
    must_reject([&] { ops::qsa_index_query_fp8(q, &heads, codes, factors, nullptr); });
    factors = Tensor(p, DType::FP32, {H});
    must_reject([&] { ops::qsa_index_query_fp8(q, nullptr, codes, factors, nullptr); });
    Tensor keys(p, DType::BF16, {D, 2}), slots(p, DType::I32, {2});
    Tensor cache(p, DType::FP8_E4M3FN, {D, 64, 1, 2}), scales(p, DType::FP32, {1, 64, 1, 1});
    must_reject([&] { ops::qsa_index_key_fp8(keys, nullptr, slots, cache, scales, nullptr); });
    scales = Tensor(p, DType::FP32, {1, 64, 1, 2});
    const ops::QsaIndexKeyNorm bad{Tensor(p, DType::BF16, {D}), Tensor(p, DType::BF16, {D - 1})};
    must_reject([&] { ops::qsa_index_key_fp8(keys, &bad, slots, cache, scales, nullptr); });
}

} // namespace

INFERNIX_OP_TEST(qsa_index_fp8) {
    check_host();
    if (t::cuda_unavailable()) { return 77; }
    for (int columns : {1, 16, 8160}) {
        query(columns, false, false);
        query(columns, true, false);
        query(columns, true, true);
    }
    for (int columns : {1, 3, 4, 5, 16, 129}) {
        for (bool merged : {false, true}) {
            key(columns, false, merged);
            key(columns, true, merged);
        }
    }
    std::puts("OK qsa_index_fp8 CUDA");
    return 0;
}
