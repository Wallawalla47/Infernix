#include "models/muse_glimmer/execution/lossless_kernels.h"

#include "core/device.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "models/muse_glimmer/geometry.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/lossless/cr_math.cuh"
#include "ops/lossless/noise_scalar.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::models::muse_glimmer::kernels {
namespace {

using Bf = __nv_bfloat16;

constexpr int D = kTargetHeadDim, kPadded = 256, kThreads = 256;
constexpr int kRow = kTargetKvHeads * D;

// BF16's nearest to an exact value, ties to even: through binary32 rounded to odd, whose last bit keeps what was cut. The noise
// twin's stochastic rounding of it with a seed.
__device__ __forceinline__ Bf exact_bf16(double value) {
    float f = __double2float_rz(value);
    if (static_cast<double>(f) != value) { f = __uint_as_float(__float_as_uint(f) | 1U); }
    const std::uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(f));
    if (!ops::lossless::noise_active()) { return __ushort_as_bfloat16(b); }
    return __ushort_as_bfloat16(ops::lossless::bf16_noise(b, value - ops::lossless::bf16_value(b), ops::lossless::value_key(value)));
}

// Code times scale holds 7 significant bits and the multiplier 24: their product is exact in binary64.
__global__ void embedding_kernel(const int* ids, const std::uint8_t* codes, Bf* out, int width, float multiplier) {
    const int t = blockIdx.x, row = ids[t], r = row % 16;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        // RG16's 144 bytes hold 16 rows of 16 values: rows r and r + 8 share a byte, then the sixteen rows' scales.
        const std::uint8_t* const unit = codes + (static_cast<std::size_t>(row / 16) * (width / 16) + i / 16) * 144;
        const int c                    = i % 16;
        const std::uint8_t byte        = unit[(c / 8) * 64 + ((c & 7) / 4) * 32 + (r & 7) * 4 + (c & 3)];
        const auto code                = static_cast<std::uint8_t>((byte >> (r < 8 ? 0 : 4)) & 15);
        const float value = ops::detail::decode_nvfp4_e2m1x2(code).x * ops::detail::decode_nvfp4_e4m3(unit[128 + r]);
        out[static_cast<std::size_t>(t) * width + i] = exact_bf16(static_cast<double>(value) * static_cast<double>(multiplier));
    }
}

__global__ void pad_scale_kernel(const Bf* x, Bf* out, float scale, std::size_t rows) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * D;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::size_t at = i / D * kPadded + i % D;
        out[at]     = exact_bf16(static_cast<double>(__bfloat162float(x[i])) * static_cast<double>(scale));
        out[at + D] = __ushort_as_bfloat16(0);
    }
}

__global__ void unpad_kernel(const Bf* x, Bf* out, std::size_t rows) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * D;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        out[i] = x[i / D * kPadded + i % D];
    }
}

// One block a key.
__global__ void gather_keys_kernel(const KeySource from, const std::uint16_t* key, const std::uint16_t* value, std::uint16_t* ko,
                                   std::uint16_t* vo) {
    const int j = blockIdx.x;
    const std::uint16_t *k = key, *v = value;
    std::size_t row = 0;
    if (j < from.count) {
        const int position = from.first + j;
        row = from.table != nullptr ? static_cast<std::size_t>(from.table[position / from.unit]) * from.unit + position % from.unit
                                    : from.lane_row + static_cast<std::size_t>(position % from.unit);
        k   = from.key;
        v   = from.value;
    } else {
        row = static_cast<std::size_t>(j - from.count);
    }
    for (int i = threadIdx.x; i < kRow; i += blockDim.x) {
        const std::size_t to = static_cast<std::size_t>(j) * kTargetKvHeads * kPadded + i / D * kPadded + i % D;
        ko[to]     = k[row * kRow + i];
        vo[to]     = v[row * kRow + i];
        ko[to + D] = 0;
        vo[to + D] = 0;
    }
}

__global__ void scale_kernel(const void* x, bool bf16, float* out, float by, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        out[i] = ops::lossless::mul_n(bf16 ? __bfloat162float(static_cast<const Bf*>(x)[i]) : static_cast<const float*>(x)[i], by);
    }
}

unsigned grid(std::size_t items) { return static_cast<unsigned>((items + kThreads - 1) / kThreads); }

} // namespace

void lossless_embedding(const int* ids, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.qtype == QType::BF16) { return embedding(ids, w, out, stream); } // the values themselves
    embedding_kernel<<<out.ne[1], kThreads, 0, stream>>>(ids, static_cast<const std::uint8_t*>(w.qdata),
                                                         static_cast<Bf*>(out.data), w.k, w.weight_multiplier);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_pad_scale(const Tensor& x, float scale, Tensor& out, cudaStream_t stream) {
    const auto rows = static_cast<std::size_t>(x.numel() / D);
    pad_scale_kernel<<<grid(rows * D), kThreads, 0, stream>>>(static_cast<const Bf*>(x.data), static_cast<Bf*>(out.data), scale, rows);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_unpad(const Tensor& x, Tensor& out, cudaStream_t stream) {
    const auto rows = static_cast<std::size_t>(x.numel() / kPadded);
    unpad_kernel<<<grid(rows * D), kThreads, 0, stream>>>(static_cast<const Bf*>(x.data), static_cast<Bf*>(out.data), rows);
    CUDA_CHECK(cudaGetLastError());
}

void lossless_gather_keys(const KeySource& from, const Tensor& key, const Tensor& value, Tensor& keys, Tensor& values,
                          cudaStream_t stream) {
    gather_keys_kernel<<<static_cast<unsigned>(keys.ne[2]), kThreads, 0, stream>>>(
        from, static_cast<const std::uint16_t*>(key.data), static_cast<const std::uint16_t*>(value.data),
        static_cast<std::uint16_t*>(keys.data), static_cast<std::uint16_t*>(values.data));
    CUDA_CHECK(cudaGetLastError());
}

void lossless_scale(const Tensor& x, float by, Tensor& out, cudaStream_t stream) {
    const auto count = static_cast<std::size_t>(x.numel());
    scale_kernel<<<grid(count), kThreads, 0, stream>>>(x.data, x.dtype == DType::BF16, static_cast<float*>(out.data), by, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::models::muse_glimmer::kernels

// This unit's copy of the noise twin's seed (ops/lossless/noise.cuh), in the Elementwise group.
INFERNIX_LOSSLESS_NOISE_UNIT(muse)
