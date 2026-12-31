// The lossless route's correctly rounded functions (src/ops/lossless/cr_math.cuh) against
// lossless_cr_oracle.py's exact results: run as python lossless_cr_oracle.py <this executable>, which
// passes the vector file (records of function, input bits, expected bits). Every result must match.
// First, the noise draw's quotient (noise.cuh's over_gap) against the division it stands for, bit for bit.

#include "ops/op_family.h"
#include "core/arena.h"
#include "core/device.h"
#include "ops/lossless/cr_math.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace infernix;
namespace ll = infernix::ops::lossless;

namespace {

__global__ void evaluate(const std::uint32_t* func, const std::uint32_t* input, std::uint32_t* out, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) { return; }
    const float x = __uint_as_float(input[i]);
    switch (func[i]) {
    case 0: out[i] = __float_as_uint(ll::cr_exp(x)); break;
    case 1: out[i] = __float_as_uint(ll::cr_sigmoid(x)); break;
    case 2: out[i] = ll::cr_sigmoid_bf16(x); break;
    case 3: out[i] = __float_as_uint(ll::cr_silu(x)); break;
    case 4: out[i] = ll::cr_silu_bf16(x); break;
    case 5: out[i] = __float_as_uint(ll::cr_softplus(x)); break;
    case 6: out[i] = __float_as_uint(ll::cr_rsqrt(x)); break;
    case 7:
    case 8: {
        float c, s;
        ll::cr_cos_sin(x, c, s);
        out[i] = __float_as_uint(func[i] == 7 ? c : s);
        break;
    }
    case 9: out[i] = __float_as_uint(ll::cr_tanh(x)); break;
    case 10: out[i] = __float_as_uint(ll::cr_log(x)); break;
    default: out[i] = 0xFFFFFFFFU; break;
    }
}

constexpr int kFunctions = 11;
const char* kNames[kFunctions] = {"exp", "sigmoid", "sigmoid_bf16", "silu", "silu_bf16", "softplus",
                                  "rsqrt", "cos", "sin", "tanh", "log"};

__global__ void over_gap_bits(const double* diff, const double* gap, unsigned long long* out, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) { return; }
    out[2 * i]     = static_cast<unsigned long long>(__double_as_longlong(ll::over_gap(diff[i], gap[i])));
    out[2 * i + 1] = static_cast<unsigned long long>(__double_as_longlong(diff[i] / gap[i]));
}

double from_bits(std::uint64_t b) {
    double d;
    std::memcpy(&d, &b, 8);
    return d;
}

// over_gap(diff, gap) = diff / gap bit for bit, gap the signed difference of two adjacent finite values: binary32 and
// BF16 at every exponent field (subnormal gaps too), both orders; diff at every scale against the gap, including
// quotients that round into binary64's subnormals and diffs that are binary64 subnormals.
int check_over_gap() {
    std::vector<double> gaps;
    for (std::uint32_t field = 0; field < 255; ++field) {
        for (const std::uint32_t mantissa : {0U, 1U, 0x2AAAAAU, 0x7FFFFEU}) {
            float r, n;
            const std::uint32_t rb = (field << 23) | mantissa, nb = rb + 1;
            std::memcpy(&r, &rb, 4);
            std::memcpy(&n, &nb, 4);
            gaps.push_back(static_cast<double>(n) - static_cast<double>(r));
            gaps.push_back(static_cast<double>(r) - static_cast<double>(n));
        }
        for (const std::uint32_t mantissa : {0U, 1U, 0x55U, 0x7EU}) { // BF16: 7 mantissa bits
            const std::uint32_t rb = ((field << 7) | mantissa) << 16, nb = (((field << 7) | mantissa) + 1) << 16;
            float r, n;
            std::memcpy(&r, &rb, 4);
            std::memcpy(&n, &nb, 4);
            gaps.push_back(static_cast<double>(n) - static_cast<double>(r));
            gaps.push_back(static_cast<double>(r) - static_cast<double>(n));
        }
    }
    std::vector<double> diff, gap;
    for (const double g : gaps) {
        for (const double f : {0.0, 0.5, 0.25, 0.75, 1.0, 1.0 - std::ldexp(1.0, -53), 0.1, 1.0 / 3.0, -0.6, 3.5, 1e-300}) {
            diff.push_back(f * g);
            gap.push_back(g);
        }
        for (const std::uint64_t b : {1ULL, 3ULL, 0x000FFFFFFFFFFFFFULL, 0x0010000000000000ULL, 0x0010000000000001ULL,
                                      0x8000000000000005ULL, 0x0000123456789ABCULL}) {
            diff.push_back(from_bits(b)); // binary64 subnormals and the smallest normals
            gap.push_back(g);
        }
    }
    const int count = static_cast<int>(diff.size());
    DeviceBuffer dd(count * 8ULL), dg(count * 8ULL), dout(count * 16ULL);
    dd.copy_from_host(diff.data(), count * 8ULL);
    dg.copy_from_host(gap.data(), count * 8ULL);
    over_gap_bits<<<(count + 255) / 256, 256>>>(static_cast<const double*>(dd.p), static_cast<const double*>(dg.p),
                                                static_cast<unsigned long long*>(dout.p), count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<unsigned long long> got(2ULL * count);
    dout.copy_to_host(got.data(), count * 16ULL);
    int wrong = 0;
    for (int i = 0; i < count; ++i) {
        if (got[2 * i] != got[2 * i + 1]) {
            if (wrong < 5) {
                std::printf("over_gap(%a, %a): 0x%016llx, the division 0x%016llx\n", diff[i], gap[i], got[2 * i],
                            got[2 * i + 1]);
            }
            ++wrong;
        }
    }
    std::printf("over_gap: %d of %d quotients the division's bits\n", count - wrong, count);
    return wrong;
}

} // namespace

INFERNIX_OP_TEST(lossless_cr_math) {
    if (argc != 2) {
        std::cerr << "usage: test_lossless_cr_math <vectors.bin> (run through lossless_cr_oracle.py)\n";
        return 2;
    }
    if (check_over_gap() != 0) {
        std::cerr << "FAIL over_gap differs from the division\n";
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    std::uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), 4);
    std::vector<std::uint32_t> func(count), input(count), want(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint32_t r[3];
        in.read(reinterpret_cast<char*>(r), 12);
        func[i] = r[0];
        input[i] = r[1];
        want[i] = r[2];
    }
    if (!in) {
        std::cerr << "FAIL could not read the vectors\n";
        return 1;
    }
    // At positive infinity both functions return positive infinity, including direct BF16 SiLU.
    for (std::uint32_t op : {3U, 4U, 5U}) {
        func.push_back(op);
        input.push_back(0x7F800000U);
        want.push_back(op == 4U ? 0x7F80U : 0x7F800000U);
        ++count;
    }
    DeviceBuffer df(count * 4ULL), dx(count * 4ULL), dout(count * 4ULL);
    df.copy_from_host(func.data(), count * 4ULL);
    dx.copy_from_host(input.data(), count * 4ULL);
    evaluate<<<(count + 255) / 256, 256>>>(static_cast<const std::uint32_t*>(df.p), static_cast<const std::uint32_t*>(dx.p),
                                          static_cast<std::uint32_t*>(dout.p), static_cast<int>(count));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint32_t> got(count);
    dout.copy_to_host(got.data(), count * 4ULL);
    std::size_t wrong[kFunctions] = {}, total[kFunctions] = {};
    for (std::uint32_t i = 0; i < count; ++i) {
        ++total[func[i]];
        if (got[i] != want[i]) {
            if (wrong[func[i]] < 5) {
                std::printf("%s(0x%08x): got 0x%08x want 0x%08x\n", kNames[func[i]], input[i], got[i], want[i]);
            }
            ++wrong[func[i]];
        }
    }
    int failures = 0;
    for (int f = 0; f < kFunctions; ++f) {
        std::printf("%s: %zu of %zu correctly rounded\n", kNames[f], total[f] - wrong[f], total[f]);
        failures += wrong[f] != 0;
    }
    if (failures != 0) {
        std::cerr << "FAIL " << failures << " functions are not correctly rounded everywhere\n";
        return 1;
    }
    return 0;
}
