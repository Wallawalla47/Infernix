#include "ops/launcher/layer_norm.h"

#include "ops/kernel/layer_norm.cuh"
#include "core/device.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::ops::detail {

namespace {

// Rows of D 1024 (Inkling 2's vision tower) or 1152 (Qwen3.5/3.6's) held by one warp each, four rows to a block
// (candidates RX-112).
template <int D>
void launch_packed(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                   cudaStream_t stream, std::int64_t rows) {
    constexpr int rows_per_block = 4;
    const unsigned grid          = static_cast<unsigned>((rows + rows_per_block - 1) / rows_per_block);
    layer_norm_packed_kernel<D, rows_per_block><<<grid, 32 * rows_per_block, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x.data), static_cast<const __nv_bfloat162*>(weight.data),
        static_cast<const __nv_bfloat162*>(bias.data), static_cast<__nv_bfloat162*>(out.data), rows, eps);
}

} // namespace

void layer_norm_launch(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps,
                       Tensor& out, cudaStream_t stream) {
    constexpr int block     = 256;
    const std::int64_t rows = x.numel() / x.ne[0];
    if (rows > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("layer_norm: launch grid exceeds CUDA limit");
    }
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x.data) | reinterpret_cast<std::uintptr_t>(weight.data) |
                           reinterpret_cast<std::uintptr_t>(bias.data) | reinterpret_cast<std::uintptr_t>(out.data)) &
                          0x3u) == 0;
    const std::int32_t d = x.ne[0];
    // A row of another width, or storage not aligned to a BF16 pair, takes the generic block kernel.
    if (aligned && (d == 1152 || d == 1024)) {
        if (d == 1152) { launch_packed<1152>(x, weight, bias, eps, out, stream, rows); }
        else { launch_packed<1024>(x, weight, bias, eps, out, stream, rows); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    layer_norm_kernel<block><<<static_cast<unsigned>(rows), block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(bias.data), static_cast<__nv_bfloat16*>(out.data),
        x.ne[0], rows, eps);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
