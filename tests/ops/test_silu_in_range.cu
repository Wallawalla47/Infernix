// silu_in_range (ops/common/math.cuh) against silu over every float: the same bits wherever it does not ask for silu itself, and it asks
// for exactly the inputs its contract names, those below -80, the infinities and the NaNs.

#include "ops/op_family.h"

#include "core/device.h"
#include "ops/common/math.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr std::uint64_t kFloats = std::uint64_t{1} << 32;

struct Counts {
    std::uint64_t special, unexpected, different;
    std::uint32_t example;
};

__global__ void compare(Counts* counts) {
    const std::uint64_t threads = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    std::uint64_t special = 0, unexpected = 0, different = 0;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < kFloats; i += threads) {
        const std::uint32_t bits = static_cast<std::uint32_t>(i);
        const float x            = __uint_as_float(bits);
        bool asks                = false;
        const float fast         = infernix::ops::silu_in_range(x, asks);
        const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
        // -80 is 0xC2A00000.
        const bool named = magnitude >= 0x7F800000U || ((bits >> 31) != 0 && magnitude > 0x42A00000U);
        special += asks;
        unexpected += asks != named;
        if (!asks && __float_as_uint(fast) != __float_as_uint(infernix::ops::silu(x))) {
            ++different;
            counts->example = bits;
        }
    }
    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->special), special);
    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->unexpected), unexpected);
    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->different), different);
}

} // namespace

INFERNIX_OP_TEST(silu_in_range) {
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
    // Below -80 to the largest finite magnitude, two infinities, both signs of every NaN.
    constexpr std::uint64_t kNamed = (0x7F7FFFFFULL - 0x42A00000ULL) + 2 + 2 * 0x7FFFFFULL;
    std::printf("special %llu (expected %llu), unexpected %llu, different %llu", static_cast<unsigned long long>(got.special),
                static_cast<unsigned long long>(kNamed), static_cast<unsigned long long>(got.unexpected), static_cast<unsigned long long>(got.different));
    if (got.different != 0) { std::printf(", e.g. 0x%08x", got.example); }
    const bool passed = got.special == kNamed && got.unexpected == 0 && got.different == 0;
    std::printf("\n%s silu_in_range\n", passed ? "OK" : "FAIL");
    return passed ? 0 : 1;
}
