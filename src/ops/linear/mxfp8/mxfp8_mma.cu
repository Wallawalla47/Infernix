#include "infernix/ops/mxfp8_product.h"

#include "core/device.h"
#include "ops/common/mma.cuh"
#include "ops/linear/fp8/fp8_a8_pair_tma_mma.cuh"
#include "ops/linear/mxfp8/mxfp8_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_format.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

// One warp computes 16 tokens by 8 rows with the same MMA layout and
// K traversal as prefill. Inactive tokens reuse token zero. Each lane
// of a quad takes four K bytes from each half of the K32 fragment.
__global__ void narrow_product(const unsigned* __restrict__ x, const std::uint8_t* __restrict__ ex,
                               const unsigned* __restrict__ w, const std::uint8_t* __restrict__ ew,
                               int n, int k, int tokens, __nv_bfloat16* __restrict__ y) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * 4 + threadIdx.x / 32) * 8;
    const int col = blockIdx.y * 16;
    const int group = lane / 4;
    const int t = col + group;
    const int t0 = t < tokens ? t : 0;
    const int t1 = t + 8 < tokens ? t + 8 : 0;
    const int scale_token = t + (lane & 1) * 8;
    const int groups = k / 32;
    const auto* a0 = x + t0 * (k / 4) + lane % 4;
    const auto* a1 = x + t1 * (k / 4) + lane % 4;
    const auto* b = w + (row + group) * (k / 4) + lane % 4;
    const auto* sa = ex + (scale_token < tokens ? scale_token : 0) * groups;
    const auto* sb = ew + (row / 16) * groups * 16 + row % 16 + group;
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll 4
    for (int g = 0; g < groups; ++g) {
        const int i = g * 8;
        mma_fp8_e4m3_scaled(c0, c1, c2, c3, a0[i], a1[i], a0[i + 4], a1[i + 4],
                            b[i], b[i + 4], sa[g], sb[16 * g]);
    }
    auto* dst = reinterpret_cast<__nv_bfloat162*>(y) + row / 2 + lane % 4;
    if (t < tokens) { dst[t * (n / 2)] = __floats2bfloat162_rn(c0, c1); }
    if (t + 8 < tokens) { dst[(t + 8) * (n / 2)] = __floats2bfloat162_rn(c2, c3); }
}

} // namespace

void mxfp8_product(const Tensor& codes, const Tensor& scales, const Weight& weight, Tensor& output,
                   cudaStream_t stream) {
    (void)detail::validate_mxfp8_weight(weight, "mxfp8_product");
    const int n = weight.n, k = weight.k, t = codes.ne[1];
    const auto plane = [t](const Tensor& p, DType type, int rows) {
        return p.data && reinterpret_cast<std::uintptr_t>(p.data) % 16 == 0 && p.dtype == type &&
               p.is_contiguous() && p.ne[0] == rows && p.ne[1] == t && p.ne[2] == 1 && p.ne[3] == 1;
    };
    if (t < 1 || t > 16384 || (k != 3072 && k != 4096 && k != 12288) ||
        !detail::mxfp8_column_invariant_route(n, k) || !plane(codes, DType::FP8_E4M3FN, k) ||
        !plane(scales, DType::U8, k / 32) || !plane(output, DType::BF16, n)) {
        throw std::invalid_argument("mxfp8_product: unsupported shape, layout or type");
    }
    auto* y = static_cast<__nv_bfloat16*>(output.data);
    if (t <= 32) {
        narrow_product<<<dim3(n / 32, (t + 15) / 16), 128, 0, stream>>>(
            static_cast<const unsigned*>(codes.data), static_cast<const std::uint8_t*>(scales.data),
            static_cast<const unsigned*>(weight.qdata), static_cast<const std::uint8_t*>(weight.scales),
            n, k, t, y);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    using namespace detail;
    const Fp8A8PairBlock32Operands p{static_cast<const std::uint8_t*>(codes.data), nullptr,
        static_cast<const std::uint32_t*>(scales.data), nullptr,
        static_cast<const std::uint8_t*>(weight.qdata), nullptr,
        static_cast<const std::uint8_t*>(weight.scales), n, k, t};
    const LinearBf16Output out{y, n};
    using Medium = Fp8A8TmaPairBlock32Schedule<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>, true>;
    using Large = Fp8A8TmaPairBlock32Schedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, true>;
    if (t <= 256) {
        launch_fp8_a8_pair_block32_tma_mma<Medium, true>(p, out, stream);
    } else {
        launch_fp8_a8_pair_block32_tma_mma<Large, true>(p, out, stream);
    }
}

} // namespace infernix::ops
