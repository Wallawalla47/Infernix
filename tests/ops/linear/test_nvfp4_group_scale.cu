// nvfp4_group_scale, nvfp4_scale_reciprocal and nvfp4_scaled_quotient (ops/linear/nvfp4/nvfp4_codec.cuh) against the divisions they stand
// for: the same byte for every magnitude a group's maximum can have, the same bits for every scale but zero, and the same 4-bit code for every
// FP32 value up to 4096 in magnitude over every scale.

#include "ops/op_family.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr std::uint64_t kMagnitudes = 0x7F800001ULL; // +0 to +infinity; fmaxf leaves no NaN

struct Counts {
    unsigned long long bytes, reciprocals, codes, quotients;
    std::uint32_t example;
};

__global__ void compare(Counts* counts) {
    namespace od                = infernix::ops::detail;
    const std::uint64_t threads = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    const std::uint64_t own     = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long bytes = 0, reciprocals = 0;
    for (std::uint64_t i = own; i < kMagnitudes; i += threads) {
        const float x = __uint_as_float(static_cast<std::uint32_t>(i));
        const std::uint8_t want = __nv_cvt_float_to_fp8(__fdiv_rn(x, 6.0F), __NV_SATFINITE, __NV_E4M3);
        if (od::nvfp4_group_scale(x) != want) {
            ++bytes;
            counts->example = static_cast<std::uint32_t>(i);
        }
    }
    if (own > 0 && own < 127) { // 127 is the NaN, which a saturating conversion never gives
        const float scale = od::decode_nvfp4_e4m3(static_cast<std::uint8_t>(own));
        reciprocals += __float_as_uint(od::nvfp4_scale_reciprocal(scale)) != __float_as_uint(__fdiv_rn(1.0F, scale));
    }
    atomicAdd(&counts->bytes, bytes);
    atomicAdd(&counts->reciprocals, reciprocals);
}

// Half of the values, by sign, over 32 scales a launch.
__global__ void compare_codes(Counts* counts, int first, std::uint32_t sign) {
    namespace od                = infernix::ops::detail;
    const std::uint32_t threads = gridDim.x * blockDim.x, own = blockIdx.x * blockDim.x + threadIdx.x;
    float scale[32], inverse[32];
    for (int s = 0; s < 32; ++s) {
        const int code = first + s < 127 ? first + s : 126;
        scale[s] = od::decode_nvfp4_e4m3(static_cast<std::uint8_t>(code)), inverse[s] = od::nvfp4_scale_reciprocal(scale[s]);
    }
    unsigned long long codes = 0, quotients = 0;
    for (std::uint64_t i = own; i <= 0x45800000ULL; i += threads) { // 0 to 4096
        const float x = __uint_as_float(static_cast<std::uint32_t>(i) | sign);
        for (int s = 0; s < 32; s += 2) {
            const float a = __fdiv_rn(x, scale[s]), b = __fdiv_rn(x, scale[s + 1]);
            const std::uint32_t want = od::pack_nvfp4_e2m1x4(make_float2(a, b), make_float2(a, b));
            const float c = od::nvfp4_scaled_quotient(x, scale[s], inverse[s]), d = od::nvfp4_scaled_quotient(x, scale[s + 1], inverse[s + 1]);
            codes += od::pack_nvfp4_e2m1x4(make_float2(c, d), make_float2(c, d)) != want;
            ++quotients;
        }
    }
    atomicAdd(&counts->codes, codes);
    atomicAdd(&counts->quotients, 2 * quotients);
}

} // namespace

INFERNIX_OP_TEST(nvfp4_group_scale) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no usable CUDA device");
        return 77;
    }
    Counts* counts = nullptr;
    CUDA_CHECK(cudaMalloc(&counts, sizeof(Counts)));
    CUDA_CHECK(cudaMemset(counts, 0, sizeof(Counts)));
    compare<<<4096, 256>>>(counts);
    CUDA_CHECK(cudaGetLastError());
    for (int first = 1; first < 127; first += 32) {
        for (const std::uint32_t sign : {0U, 0x80000000U}) {
            compare_codes<<<4096, 256>>>(counts, first, sign);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    Counts got{};
    CUDA_CHECK(cudaMemcpy(&got, counts, sizeof(Counts), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(counts));
    const bool passed = got.bytes == 0 && got.reciprocals == 0 && got.codes == 0 && got.quotients != 0;
    std::printf("%llu magnitudes: %llu other scales (e.g. 0x%08X), %llu other reciprocals; %llu quotients, %llu pairs of other codes\n%s nvfp4_group_scale\n",
                static_cast<unsigned long long>(kMagnitudes), got.bytes, got.example, got.reciprocals, got.quotients, got.codes, passed ? "OK" : "FAIL");
    return passed ? 0 : 1;
}
