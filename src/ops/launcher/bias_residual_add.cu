// Implements: include/infernix/ops/bias_residual_add.h
// Finite dispatch: aligned BF16x8 production route, BF16x2 route for other even widths, then the
// scalar route for odd widths or two-byte-aligned sliced storage.
#include "ops/launcher/bias_residual_add.h"

#include "ops/common/math.h"
#include "ops/kernel/bias_residual_add.cuh"
#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace infernix::ops {

// The scalar route (odd widths, two-byte-aligned sliced storage). A non-template kernel is defined in its one launcher
// translation unit: the bench that includes the header links the Ops archive too.
__global__ void bias_residual_add_kernel(const __nv_bfloat16* y, const __nv_bfloat16* bias, __nv_bfloat16* x,
                                         std::int32_t d, std::int64_t n) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const __nv_bfloat16 t = __float2bfloat16_rn(__bfloat162float(y[i]) + __bfloat162float(bias[i % d]));
        x[i]                  = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(t));
    }
}

} // namespace infernix::ops

namespace infernix::ops::detail {

void bias_residual_add_launch(const Tensor& y, const Tensor& bias, Tensor& x, cudaStream_t stream) {
    constexpr int block     = 256;
    const std::int64_t n    = x.numel();
    const std::int64_t rows = n / x.ne[0];
    const auto addresses    = reinterpret_cast<std::uintptr_t>(y.data) |
                           reinterpret_cast<std::uintptr_t>(bias.data) |
                           reinterpret_cast<std::uintptr_t>(x.data);
    if ((x.ne[0] % 8) == 0 && (addresses & (alignof(Bf16x8Pack) - 1)) == 0 &&
        n / 8 <= std::numeric_limits<std::uint32_t>::max()) {
        const auto total = static_cast<std::uint32_t>(n / 8);
        bias_residual_add_bf16x8_kernel<block, 1>
            <<<static_cast<unsigned>(div_up(static_cast<std::int64_t>(total), static_cast<std::int64_t>(block))),
               block, 0, stream>>>(static_cast<const Bf16x8Pack*>(y.data),
                                   static_cast<const Bf16x8Pack*>(bias.data), static_cast<Bf16x8Pack*>(x.data),
                                   static_cast<std::uint32_t>(x.ne[0] / 8), total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool paired = (x.ne[0] % 2) == 0 && (addresses & 0x3u) == 0;
    if (paired && rows <= std::numeric_limits<std::int32_t>::max()) {
        const std::int32_t pairs = x.ne[0] / 2;
        const unsigned grid_x    = static_cast<unsigned>(div_up(pairs, block * kBiasResidualAddPairsPerThread));
        const unsigned grid_y    = static_cast<unsigned>(
            std::min<std::int64_t>(rows, std::numeric_limits<unsigned short>::max()));
        bias_residual_add_bf16x2_kernel<block><<<dim3(grid_x, grid_y, 1u), block, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(y.data), static_cast<const __nv_bfloat162*>(bias.data),
            static_cast<__nv_bfloat162*>(x.data), pairs, static_cast<std::int32_t>(rows));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int grid = static_cast<int>(std::min<std::int64_t>(
        div_up(n, static_cast<std::int64_t>(block)), std::numeric_limits<int>::max()));
    bias_residual_add_kernel<<<grid, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(y.data),
                                                         static_cast<const __nv_bfloat16*>(bias.data),
                                                         static_cast<__nv_bfloat16*>(x.data), x.ne[0], n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
