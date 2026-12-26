// nvfp4_group_scale and nvfp4_scale_reciprocal (ops/linear/nvfp4/nvfp4_codec.cuh) against the divisions they stand for: the same byte for
// every magnitude a group's maximum can have, and the same bits for every scale but zero.

#include "ops/op_family.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr std::uint64_t kMagnitudes = 0x7F800001ULL; // +0 to +infinity; fmaxf leaves no NaN

struct Counts {
    unsigned long long bytes, reciprocals;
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
    Counts got{};
    CUDA_CHECK(cudaMemcpy(&got, counts, sizeof(Counts), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(counts));
    const bool passed = got.bytes == 0 && got.reciprocals == 0;
    std::printf("%llu magnitudes: %llu other scales (e.g. 0x%08X), %llu other reciprocals\n%s nvfp4_group_scale\n",
                static_cast<unsigned long long>(kMagnitudes), got.bytes, got.example, got.reciprocals, passed ? "OK" : "FAIL");
    return passed ? 0 : 1;
}
