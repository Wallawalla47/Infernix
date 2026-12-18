#include "infernix/ops/clamped_relu2.h"

#include "core/pdl.cuh"
#include "ops/common/canonical_math.h"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

struct alignas(16) Pack {
    __nv_bfloat16 x[8];
};

__global__ void clamped_relu2_kernel(Pack* data) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl::enter();
    auto p = data[i];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = __bfloat162float(p.x[j]);
        // A one-ulp clamp error can move the square across a BF16
        // midpoint. Keep the canonical FP32 value through the square.
        const float y = x <= 0 ? 0 : 16.0F * canon::tanh_c(x * (1.0F / 16.0F));
        p.x[j] = __float2bfloat16_rn(y * y);
    }
    data[i] = p;
}

} // namespace

void clamped_relu2(Tensor& x, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || !x.data || reinterpret_cast<std::uintptr_t>(x.data) % 16 ||
        (x.ne[0] != 4096 && x.ne[0] != 12288) || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.numel() / 1024 > 2147483647) {
        throw std::invalid_argument("clamped_relu2 requires aligned contiguous BF16 shared or dense activations");
    }
    // 128 lanes x 8 elements. Both supported widths are whole CTAs.
    const pdl::LaunchConfig config{dim3(static_cast<unsigned>(x.numel() / 1024)), dim3(128), 0, stream};
    const auto error = pdl::launch_consumer(config, clamped_relu2_kernel, static_cast<Pack*>(x.data));
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

} // namespace infernix::ops
