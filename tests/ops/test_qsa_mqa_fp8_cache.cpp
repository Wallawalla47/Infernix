// Byte-level oracle for Mistral's sparse MQA cache. Decode an explicit
// E4M3 lattice and find the nearest two values by binary search.
#include "ops/op_family.h"
#include "infernix/ops/qsa_mqa_fp8_cache.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ops = infernix::ops;
namespace t = infernix::test;
using infernix::DType;
using infernix::Tensor;
using Word = std::uint16_t;
using Byte = std::uint8_t;

double decode(int code) {
    const int e = (code >> 3) & 15;
    const double magnitude = std::ldexp((e ? 8 : 0) + (code & 7), std::max(e, 1) - 10);
    return code & 128 ? -magnitude : magnitude;
}

Byte nearest(double value) {
    static const auto lattice = [] {
        std::array<double, 127> a{};
        for (int i = 0; i <= 126; ++i) { a[i] = decode(i); }
        return a;
    }();
    const double x = std::abs(value);
    int i = static_cast<int>(std::lower_bound(lattice.begin(), lattice.end(), x) - lattice.begin());
    if (i > 126) { i = 126; }
    if (i && (2 * x < lattice[i - 1] + lattice[i] ||
              ((i & 1) && 2 * x == lattice[i - 1] + lattice[i]))) { --i; }
    return static_cast<Byte>(i | (std::signbit(value) ? 128 : 0));
}

void encode(const Word* x, Byte* row, float floor) {
    for (int g = 0; g < 4; ++g) {
        double peak = static_cast<float>(448 * floor);
        for (int j = 128 * g; j < 128 * (g + 1); ++j) {
            peak = std::max(peak, std::abs(static_cast<double>(t::bf16_to_f32(x[j]))));
        }
        float scale = peak == 0 ? 0 : 0x1p-126F;
        while (448.0 * scale < peak) { scale *= 2; }
        std::memcpy(row + 512 + g * 4, &scale, 4);
        for (int j = 128 * g; j < 128 * (g + 1); ++j) {
            const double v = t::bf16_to_f32(x[j]);
            row[j] = nearest(scale ? v / scale : v);
        }
    }
}

void unpack(const Byte* src, Word* dest) {
    for (int d = 0; d < 512; ++d) {
        float scale;
        std::memcpy(&scale, src + 512 + 4 * (d / 128), 4);
        dest[d] = t::f32_to_bf16(static_cast<float>(decode(src[d]) * scale));
    }
}

template <class T>
void check(const t::GuardedDeviceBuffer& buffer, const std::vector<T>& expected, const std::string& name) {
    const auto got = t::from_device<T>(buffer.data(), expected.size());
    const auto bad = std::mismatch(got.begin(), got.end(), expected.begin());
    if (bad.first != got.end()) {
        throw std::runtime_error(name + " at " + std::to_string(bad.first - got.begin()) +
                                 " expected " + std::to_string(*bad.second) +
                                 " got " + std::to_string(*bad.first));
    }
    if (buffer.verify_guards(name)) { throw std::runtime_error(name); }
}

// T=8160 visits every finite BF16 absolute maximum, including the full
// subnormal range. Mix each with signed zeros, half-steps and smaller values.
void run(int n, float floor) {
    const int pages = (n + 63) / 64 + 2;
    const int capacity = pages * 64;
    std::vector<Word> data(n * 512), keys(n * 256), values(n * 256);
    for (int i = 0; i < n * 4; ++i) {
        auto* x = data.data() + i * 128;
        const int peak = n == 8160 ? i : (i % 5 == 0 ? 0 : 0x43e0 + (i % 7 - 3) * 128);
        for (int j = 0; j < 128; ++j) {
            x[j] = static_cast<Word>(std::max(0, peak - (j * 43) % 1521) | ((j & 1) << 15));
        }
        x[1] = 0x8000;
        if (peak == 0x43e0) {
            x[2] = t::f32_to_bf16(1.0625F);
            x[3] = t::f32_to_bf16(-1.1875F);
        }
    }
    for (int i = 0; i < n; ++i) {
        std::copy_n(data.data() + i * 512, 256, keys.data() + i * 256);
        std::copy_n(data.data() + i * 512 + 256, 256, values.data() + i * 256);
    }
    auto dk = t::to_device(keys), dv = t::to_device(values);
    infernix::DeviceBuffer writes(n * 4), reads(n * 4);
    t::GuardedDeviceBuffer storage(capacity * 528), result(n * 1024);
    Tensor k(dk.p, DType::BF16, {256, n}), v(dv.p, DType::BF16, {256, n});
    Tensor w(writes.p, DType::I32, {n}), r(reads.p, DType::I32, {n});
    Tensor cache(storage.data(), DType::U8, {528, 64, pages});
    Tensor out(result.data(), DType::BF16, {512, n});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create FP8 stream");
    {
        infernix::DecodeGraphDefinition def;
        infernix::DecodeGraphExecutable exec;
        def.capture(stream, [&] {
            ops::qsa_mqa_fp8_write(k, v, w, cache, floor, stream);
            ops::qsa_mqa_fp8_gather(cache, r, out, stream);
        });
        exec.instantiate(def);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<int> slots(n), gather(n);
            std::vector<Byte> expected(storage.bytes(), 0x5a);
            std::vector<Word> decoded(n * 512, 0x5a5a);
            for (int i = 0; i < n; ++i) {
                slots[i] = pass && i % 5 == 1 ? -1 : (63 + 61 * pass + capacity - i) % capacity;
                if (slots[i] >= 0) {
                    encode(data.data() + i * 512, expected.data() + 528 * slots[i], floor);
                }
            }
            for (int i = 0; i < n; ++i) {
                gather[i] = slots[pass && i % 3 == 0 ? 0 : n - 1 - i];
                if (gather[i] >= 0) {
                    unpack(expected.data() + 528 * gather[i], decoded.data() + 512 * i);
                }
            }
            storage.fill(0x5a);
            result.fill(0x5a);
            writes.copy_from_host(slots.data(), writes.bytes);
            reads.copy_from_host(gather.data(), reads.bytes);
            exec.launch(stream);
            t::cuda_check(cudaStreamSynchronize(stream), "FP8 graph");
            const auto tag = std::to_string(n) + " pass " + std::to_string(pass);
            check(storage, expected, "cache " + tag);
            check(result, decoded, "gather " + tag);
            if (pass == 0 && n == 129) {
                // Replace V1's scale with K0's zero scale on the first
                // written row. Its gathered V1 must change in isolation.
                auto* row = expected.data() + slots[0] * 528;
                std::memcpy(row + 524, row + 512, 4);
                auto changed = decoded;
                unpack(row, changed.data() + (n - 1) * 512);
                if (changed == decoded) { throw std::runtime_error("insensitive V1 scale fixture"); }
                storage.copy_from_host(expected.data(), expected.size());
                ops::qsa_mqa_fp8_gather(cache, r, out, stream);
                t::cuda_check(cudaStreamSynchronize(stream), "mutated gather");
                check(result, changed, "V1 scale mutation");
            }
        }
    }
    t::cuda_check(cudaStreamDestroy(stream), "destroy FP8 stream");
}

} // namespace

INFERNIX_OP_TEST(qsa_mqa_fp8_cache) {
    if (nearest(-0.0) != 128 || nearest(1.0625) != 56 || nearest(-1.1875) != 186 ||
        decode(126) != 448 || decode(1) != 0x1p-9) {
        throw std::runtime_error("FP8 cache oracle anchors");
    }
    if (t::cuda_unavailable()) { return 77; }
    const auto reject = [](auto call) {
        try { call(); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted invalid FP8 cache arguments");
    };
    infernix::DeviceBuffer buf(528 * 64);
    Tensor cache(buf.p, DType::U8, {528, 64, 1}), slots(buf.p, DType::I32, {1});
    Tensor x(buf.p, DType::BF16, {256, 1});
    for (float bad : {-1.0F, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        reject([&] { ops::qsa_mqa_fp8_write(x, x, slots, cache, bad, nullptr); });
    }
    reject([&] { ops::qsa_mqa_fp8_gather(cache, slots, x, nullptr); });
    cache = Tensor(buf.p, DType::U8, {516, 64, 1});
    reject([&] { ops::qsa_mqa_fp8_write(x, x, slots, cache, 0, nullptr); });
    for (int n : {1, 16, 129, 8160}) { run(n, 0); }
    run(17, 0.125F);
    run(65, 0.126F);
    std::puts("OK qsa_mqa_fp8_cache CUDA");
    return 0;
}
