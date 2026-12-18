#include "infernix/ops/mxfp8_activation.h"

#include "core/pdl.cuh"

#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

__device__ __forceinline__ float scaled(unsigned word, float inverse) {
    // Preserve BF16 subnormals even if the caller builds with FTZ.
    float value;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(__uint_as_float(word << 16)), "f"(inverse));
    return value;
}

__device__ __forceinline__ unsigned encode(unsigned pair, float inverse) {
    const float2 x = make_float2(scaled(pair, inverse), scaled(pair >> 16, inverse));
    return __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
}

// Eight lanes per group. The input widths are whole CTAs.
__global__ void activation_kernel(const uint2* input, unsigned* codes, unsigned char* exponents, bool flush) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl::enter();
    const auto v = input[i];
    const unsigned a = __vmaxu2(v.x & 0x7fff7fffU, v.y & 0x7fff7fffU);
    unsigned peak = max(a & 0xffffU, a >> 16);
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) {
        peak = max(peak, __shfl_xor_sync(0xffffffffU, peak, mask, 8));
    }
    // 448 = 1.75 * 2^8. The input and output exponent biases cancel.
    const int e = max(0, static_cast<int>(peak >> 7) - 8 + ((peak & 127) > 96));
    const float inverse = __uint_as_float(static_cast<unsigned>(254 - e) << 23);
    if (threadIdx.x % 8 == 0) { exponents[i / 8] = static_cast<unsigned char>(e); }
    const unsigned packed = encode(v.x, inverse) | (encode(v.y, inverse) << 16);
    codes[i] = flush && !e ? packed & 0x80808080U : packed;
}

} // namespace

void mxfp8_activation(const Tensor& x, Tensor& codes, Tensor& exponents, Mxfp8ZeroScale zero, cudaStream_t stream) {
    const int k = x.ne[0], t = x.ne[1];
    const auto valid = [t](const Tensor& a, DType type, int width, int alignment) {
        return a.data && reinterpret_cast<std::uintptr_t>(a.data) % alignment == 0 &&
               a.dtype == type && a.is_contiguous() && a.ne[0] == width && a.ne[1] == t &&
               a.ne[2] == 1 && a.ne[3] == 1;
    };
    if ((zero != Mxfp8ZeroScale::MinimumPower && zero != Mxfp8ZeroScale::FlushToZero) ||
        (k != 768 && k != 3072 && k != 4096 && k != 12288) || t < 1 || t > (1 << 20) ||
        !valid(x, DType::BF16, k, 8) || !valid(codes, DType::FP8_E4M3FN, k, 4) ||
        !valid(exponents, DType::U8, k / 32, 1)) {
        throw std::invalid_argument("MXFP8 activation dimensions, format or alignment");
    }
    constexpr unsigned threads = 64;
    const pdl::LaunchConfig config{dim3(static_cast<unsigned>(x.numel() / (threads * 4))), dim3(threads), 0, stream};
    const auto error = pdl::launch_consumer(config, activation_kernel, static_cast<const uint2*>(x.data),
                                            static_cast<unsigned*>(codes.data),
                                            static_cast<unsigned char*>(exponents.data), zero == Mxfp8ZeroScale::FlushToZero);
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

} // namespace infernix::ops
