// The shared FP8 (E4M3) and FP4 (E2M1) decodes (ops/common/fp_codec.cuh, CU-05) against an exact oracle: every code,
// every E4M3 pair and every E2M1 pair, decoded on the GPU by each function and compared bit for bit with the value the
// code's fields give (sign, exponent, mantissa; FP64 on the host).

#include "ops/common/fp_codec.cuh"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

// E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits; S.1111.111 is NaN; no infinities.
double e4m3_oracle(unsigned code) {
    const unsigned e = (code >> 3) & 0xF, m = code & 7;
    if (e == 15 && m == 7) { return std::nan(""); }
    const double magnitude = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, static_cast<int>(e) - 7);
    return (code & 0x80) ? -magnitude : magnitude;
}

// E2M1: 1 sign, 2 exponent (bias 1), 1 mantissa bit.
double e2m1_oracle(unsigned code) {
    const unsigned e = (code >> 1) & 3, m = code & 1;
    const double magnitude = e == 0 ? m * 0.5 : (1.0 + m / 2.0) * std::ldexp(1.0, static_cast<int>(e) - 1);
    return (code & 8) ? -magnitude : magnitude;
}

struct Decoded {
    float e4m3_float[256];
    std::uint16_t e4m3_half[256];
    float e4m3_finite[256];
    float e4m3x2_float[65536 * 2];
    std::uint32_t e4m3x2_half2[65536];
    std::uint32_t e4m3x2_bf16x2[65536];
    float e2m1x2_float[256 * 2];
    std::uint32_t e2m1x2_half2[256];
};

__global__ void decode_all(Decoded* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) {
        const auto pair            = static_cast<std::uint16_t>(i);
        const float2 f             = infernix::ops::e4m3x2_to_float2(pair);
        out->e4m3x2_float[2 * i]   = f.x;
        out->e4m3x2_float[2 * i + 1] = f.y;
        const __half2 h            = infernix::ops::e4m3x2_to_half2(pair);
        out->e4m3x2_half2[i]       = static_cast<std::uint32_t>(__half_as_ushort(__low2half(h))) |
                               (static_cast<std::uint32_t>(__half_as_ushort(__high2half(h))) << 16);
        out->e4m3x2_bf16x2[i] = infernix::ops::e4m3x2_to_bf16x2_bits(pair);
    }
    if (i < 256) {
        const auto code      = static_cast<std::uint8_t>(i);
        out->e4m3_float[i]   = infernix::ops::e4m3_to_float(code);
        out->e4m3_half[i]    = __half_as_ushort(infernix::ops::e4m3_to_half(code));
        out->e4m3_finite[i]  = infernix::ops::e4m3_finite_to_float(i);
        const float2 f       = infernix::ops::e2m1x2_to_float2(code);
        out->e2m1x2_float[2 * i]     = f.x;
        out->e2m1x2_float[2 * i + 1] = f.y;
        const __half2 h2     = infernix::ops::e2m1x2_to_half2(code);
        out->e2m1x2_half2[i] = static_cast<std::uint32_t>(__half_as_ushort(__low2half(h2))) |
                               (static_cast<std::uint32_t>(__half_as_ushort(__high2half(h2))) << 16);
    }
}

// Exact value and sign (zeros included: 0x80 and 0x8 are -0); every E4M3 and E2M1 value is exact in float, FP16 and
// BF16. A NaN is compared by class only.
bool same(float got, double want) {
    if (std::isnan(want)) { return std::isnan(got); }
    return static_cast<double>(got) == want && std::signbit(got) == std::signbit(want);
}
float half_bits_value(std::uint16_t bits) {
    const __half_raw raw{bits};
    return __half2float(__half(raw));
}
float bf16_bits_value(std::uint16_t bits) {
    std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &wide, 4);
    return value;
}

} // namespace

INFERNIX_OP_TEST(fp_codec) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    Decoded* device = nullptr;
    if (cudaMalloc(&device, sizeof(Decoded)) != cudaSuccess) { return 1; }
    decode_all<<<65536 / 256, 256>>>(device);
    std::vector<Decoded> host(1);
    if (cudaMemcpy(host.data(), device, sizeof(Decoded), cudaMemcpyDeviceToHost) != cudaSuccess) { return 1; }
    cudaFree(device);
    const Decoded& d = host[0];
    int failures     = 0;
    const auto fail  = [&](const char* what, unsigned code, double got, double want) {
        if (++failures <= 10) { std::printf("FAIL %s code 0x%04x: got %.9g, want %.9g\n", what, code, got, want); }
    };
    for (unsigned c = 0; c < 256; ++c) {
        const double want = e4m3_oracle(c);
        if (!same(d.e4m3_float[c], want)) { fail("e4m3_to_float", c, d.e4m3_float[c], want); }
        if (!same(half_bits_value(d.e4m3_half[c]), want)) { fail("e4m3_to_half", c, half_bits_value(d.e4m3_half[c]), want); }
        // Finite codes decode exactly; the NaN codes read as +-480 (the field decode's documented reading).
        const double finite = std::isnan(want) ? ((c & 0x80) ? -480.0 : 480.0) : want;
        if (!same(d.e4m3_finite[c], finite)) { fail("e4m3_finite_to_float", c, d.e4m3_finite[c], finite); }
        const double lo = e2m1_oracle(c & 0xF), hi = e2m1_oracle(c >> 4);
        if (!same(d.e2m1x2_float[2 * c], lo) || !same(d.e2m1x2_float[2 * c + 1], hi)) {
            fail("e2m1x2_to_float2", c, d.e2m1x2_float[2 * c], lo);
        }
        if (!same(half_bits_value(static_cast<std::uint16_t>(d.e2m1x2_half2[c])), lo) ||
            !same(half_bits_value(static_cast<std::uint16_t>(d.e2m1x2_half2[c] >> 16)), hi)) {
            fail("e2m1x2_to_half2", c, half_bits_value(static_cast<std::uint16_t>(d.e2m1x2_half2[c])), lo);
        }
    }
    for (unsigned p = 0; p < 65536; ++p) {
        const double lo = e4m3_oracle(p & 0xFF), hi = e4m3_oracle(p >> 8);
        if (!same(d.e4m3x2_float[2 * p], lo) || !same(d.e4m3x2_float[2 * p + 1], hi)) {
            fail("e4m3x2_to_float2", p, d.e4m3x2_float[2 * p], lo);
        }
        if (!same(half_bits_value(static_cast<std::uint16_t>(d.e4m3x2_half2[p])), lo) ||
            !same(half_bits_value(static_cast<std::uint16_t>(d.e4m3x2_half2[p] >> 16)), hi)) {
            fail("e4m3x2_to_half2", p, half_bits_value(static_cast<std::uint16_t>(d.e4m3x2_half2[p])), lo);
        }
        if (!same(bf16_bits_value(static_cast<std::uint16_t>(d.e4m3x2_bf16x2[p])), lo) ||
            !same(bf16_bits_value(static_cast<std::uint16_t>(d.e4m3x2_bf16x2[p] >> 16)), hi)) {
            fail("e4m3x2_to_bf16x2_bits", p, bf16_bits_value(static_cast<std::uint16_t>(d.e4m3x2_bf16x2[p])), lo);
        }
    }
    std::printf("%s: %d failure(s) over 256 codes, 65,536 E4M3 pairs and 256 E2M1 pairs\n",
                failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
