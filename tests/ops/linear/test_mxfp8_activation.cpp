// Dynamic MXFP8 codes and scale bytes. Exhaust every finite BF16 peak,
// including both sides of the 448 power-of-two thresholds. Use only
// scalar FP64 values and distances to adjacent represented E4M3 codes.
#include "ops/op_family.h"
#include "core/decode_graph.h"
#include "infernix/ops/mxfp8_activation.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

void run(int k, int tokens) {
    const int n = k * tokens;
    t::GuardedDeviceBuffer x(n * 2), q(n), s(n / 32);
    const Tensor input(x.data(), DType::BF16, {k, tokens});
    Tensor codes(q.data(), DType::FP8_E4M3FN, {k, tokens}), scales(s.data(), DType::U8, {k / 32, tokens});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "activation stream");
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
    def.capture(stream, [&] { ops::mxfp8_activation(input, codes, scales, stream); });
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
        else { ops::mxfp8_activation(input, codes, scales, stream); }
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
                const int want = nearest(std::ldexp(magnitude(words[i]), 127 - e)) | ((words[i] >> 8) & 128);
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
} // namespace

INFERNIX_OP_TEST(mxfp8_activation) {
    if (t::cuda_unavailable()) { return 77; }
    run(768, 17);
    run(3072, 340);
    run(4096, 1);
    run(12288, 129);
    return 0;
}
