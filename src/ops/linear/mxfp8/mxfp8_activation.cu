#include "infernix/ops/mxfp8_activation.h"

#include "core/pdl.cuh"
#include "ops/linear/mxfp8/mxfp8_group.cuh"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

// Eight lanes per group. The input widths are whole CTAs.
__global__ void activation_kernel(const uint2* input, unsigned* codes, unsigned char* exponents, bool flush) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl::enter();
    const auto v = input[i];
    const int e  = mxfp8_group::exponent(mxfp8_group::peak(v));
    if (threadIdx.x % 8 == 0) { exponents[i / 8] = static_cast<unsigned char>(e); }
    const unsigned packed = mxfp8_group::encode(v.x, e) | (mxfp8_group::encode(v.y, e) << 16);
    codes[i] = flush && !e ? packed & 0x80808080U : packed;
}

__global__ void round_kernel(uint2* values) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl::enter();
    values[i] = mxfp8_group::rounded(values[i]);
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

void mxfp8_round(Tensor& x, cudaStream_t stream) {
    constexpr unsigned threads = 64;
    if (!x.data || reinterpret_cast<std::uintptr_t>(x.data) % 8 || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] <= 0 ||
        x.ne[0] % (4 * threads) || x.ne[1] < 1 || x.ne[1] > (1 << 20) || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("MXFP8 rounding takes contiguous BF16 columns of a multiple of 256 values");
    }
    const pdl::LaunchConfig config{dim3(static_cast<unsigned>(x.numel() / (threads * 4))), dim3(threads), 0, stream};
    const auto error = pdl::launch_consumer(config, round_kernel, static_cast<uint2*>(x.data));
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

} // namespace infernix::ops
