#include "infernix/ops/mxfp8_product.h"

#include "core/device.h"
#include "ops/common/canonical_math.h"
#include "ops/linear/mxfp8/mxfp8_format.h"
#include "ops/lossless/wide.cuh"

#include <algorithm>
#include <stdexcept>

namespace infernix::ops {
namespace {

using Byte = std::uint8_t;

__device__ __forceinline__ int signed_code(unsigned v) {
    return v & 128 ? -canon::e4m3_scaled(v) : canon::e4m3_scaled(v);
}

// One warp per dot. A term is two integers times 2^(ea+ew-bias).
// E4M3 is an integer times 2^-9 and E2M1 times 2^-1. The exponent
// bytes contribute -254, so bias is 272 or 264. The largest product
// is below 2^36. Even a full 12,288-term dot fits in 558 bits. The
// extra words allow a shifted high limb at ea+ew+20 <= 528.
template <bool Expert>
__global__ void product_kernel(const Byte* x, const Byte* ex, int k, const Byte* w, const Byte* ew, int n,
                               const int* input_columns, const LosslessTile* tiles, const int* output_columns,
                               int columns, std::uint16_t* out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const int src = input_columns ? input_columns[t] : t;
        const int dst = output_columns ? output_columns[t] : t;
        if (dst < 0) { continue; }
        const auto target = static_cast<std::size_t>(dst) * n + row;
        if (src < 0) {
            if (!lane) { out[target] = 0; }
            continue;
        }
        const int groups = k / 32;
        const auto* codes = x + static_cast<std::size_t>(src) * k;
        const auto* scales = ex + static_cast<std::size_t>(src) * groups;
        const auto* matrix = w;
        if constexpr (Expert) {
            constexpr std::size_t up_bytes = (4096 / 16) * (768 / 32) * 272;
            matrix = tiles[t / 64].record + (k == 768 ? 0 : up_bytes);
        }
        const auto exponent_at = [&](int g) {
            const auto unit = static_cast<std::size_t>(row / 16) * groups + g;
            if constexpr (Expert) { return scales[g] + matrix[unit * 272 + 256 + row % 16]; }
            else { return scales[g] + ew[unit * 16 + row % 16]; }
        };
        const auto term_at = [&](int g) {
            const int a = signed_code(codes[32 * g + lane]);
            int b;
            if constexpr (Expert) {
                const auto unit = static_cast<std::size_t>(row / 16) * groups + g;
                const auto* u = matrix + unit * 272;
                const unsigned pair = u[32 * (lane / 4) + 4 * (row % 8) + lane % 4];
                b = canon::e2m1_x2((pair >> ((row & 8) ? 4 : 0)) & 15);
            } else {
                b = signed_code(matrix[static_cast<std::size_t>(row) * k + 32 * g + lane]);
            }
            return static_cast<long long>(a) * b;
        };
        // A signed dense sum needs at most 36 + 14 magnitude
        // bits before alignment (K <= 12288), an expert sum
        // 18 + 4 + 12 (K <= 4096). These bounds apply to every
        // subset too. Keep outliers on the full accumulator.
        int lo = 512, hi = 0;
        for (int g = lane; g < groups; g += 32) {
            const int exponent = exponent_at(g);
            lo = min(lo, exponent);
            hi = max(hi, exponent);
        }
        lo = __reduce_min_sync(0xffffffff, lo);
        hi = __reduce_max_sync(0xffffffff, hi);
        constexpr int bias = Expert ? 264 : 272;
        if (hi - lo <= (Expert ? 29 : 13)) {
            unsigned long long bits = 0;
            for (int g = 0; g < groups; ++g) {
                bits += static_cast<unsigned long long>(term_at(g)) << (exponent_at(g) - lo);
            }
            for (int step = 16; step; step >>= 1) {
                bits += __shfl_down_sync(0xffffffff, bits, step);
            }
            if (!lane) {
                const bool negative = (bits >> 63) != 0;
                if (negative) { bits = 0ULL - bits; }
                const std::uint32_t mag[] = {static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(bits >> 32)};
                out[target] = static_cast<std::uint16_t>(lossless::round_magnitude(mag, lo - bias, negative, true));
            }
            continue;
        }
        lossless::Wide<19> sum;
        sum.clear();
        for (int g = 0; g < groups; ++g) {
            const int exponent = exponent_at(g);
            const long long term = term_at(g);
            const long long high = term >> 20;
            sum.add(term - high * (1LL << 20), exponent);
            sum.add(high, exponent + 20);
        }
        sum.warp_sum();
        if (!lane) {
            std::uint32_t mag[19];
            const bool negative = sum.finish(mag);
            out[target] = static_cast<std::uint16_t>(lossless::round_magnitude(mag, -bias, negative, true));
        }
    }
}

template <bool Expert>
void product(const Tensor& x, const Tensor& scales, const Byte* w, const Byte* ew,
             const int* in, int columns, const LosslessTile* tiles, Tensor& out, const int* dst, cudaStream_t stream) {
    const int k = x.ne[0], n = out.ne[0];
    const auto plane = [](const Tensor& a, DType type) {
        return a.data && a.dtype == type && a.is_contiguous() && a.ne[1] > 0 && a.ne[2] == 1 && a.ne[3] == 1;
    };
    if (!plane(x, DType::FP8_E4M3FN) || !plane(scales, DType::U8) || scales.ne[0] != k / 32 ||
        scales.ne[1] != x.ne[1] || !plane(out, DType::BF16) || reinterpret_cast<std::uintptr_t>(out.data) % 2 ||
        columns <= 0 || columns > (1 << 20) || (!in && columns > x.ne[1]) || (!dst && columns > out.ne[1])) {
        throw std::invalid_argument("MXFP8 product dimensions or storage");
    }
    product_kernel<Expert><<<dim3(n / 4, std::min(columns, 65535)), 128, 0, stream>>>(
        static_cast<const Byte*>(x.data), static_cast<const Byte*>(scales.data), k, w, ew, n,
        in, tiles, dst, columns, static_cast<std::uint16_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void lossless_mxfp8_product(const Tensor& codes, const Tensor& scales, const Weight& weight, Tensor& output,
                            cudaStream_t stream) {
    (void)detail::validate_mxfp8_weight(weight, "lossless MXFP8 product");
    if (weight.n != output.ne[0] || weight.k != codes.ne[0] || output.ne[1] != codes.ne[1] ||
        (weight.k != 3072 && weight.k != 4096 && weight.k != 12288)) {
        throw std::invalid_argument("MXFP8 dense product geometry");
    }
    product<false>(codes, scales, static_cast<const Byte*>(weight.qdata), static_cast<const Byte*>(weight.scales),
                   nullptr, codes.ne[1], nullptr, output, nullptr, stream);
}

void lossless_mxfp4_mxfp8_tiles(const Tensor& codes, const Tensor& scales, const std::int32_t* input_columns,
                                int columns, const LosslessTile* tiles, Tensor& output,
                                const std::int32_t* output_columns, cudaStream_t stream) {
    if (!tiles || columns % 64 || !((codes.ne[0] == 768 && output.ne[0] == 4096) ||
                                    (codes.ne[0] == 4096 && output.ne[0] == 768))) {
        throw std::invalid_argument("MXFP4 by MXFP8 expert tile geometry");
    }
    product<true>(codes, scales, nullptr, nullptr, input_columns, columns, tiles, output, output_columns, stream);
}

} // namespace infernix::ops
