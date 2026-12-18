#include "infernix/ops/qsa_index_fp8.h"

#include "core/paged_kv_cache.h"
#include "core/pdl.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr int kDim           = 128;
constexpr int kHeads         = 4;
constexpr int kThreads       = kHeads * kWarpSize;
constexpr int kMerged        = kDim + kHeads;
constexpr float kWeightScale = 0x1.6a09e6p-5F; // RN32(1/sqrt(128*4))

struct Values {
    float x[4];
};

__device__ __forceinline__ Values load_four(uint2 v) {
    return {{__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000U),
             __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000U)}};
}

__device__ __forceinline__ float sum(const Values& v) {
    return warp_sum((v.x[0] + v.x[1]) + (v.x[2] + v.x[3]));
}

__device__ __forceinline__ void normalize(Values& v, Values weight, Values bias) {
    const float mean = sum(v) / kDim;
    Values square;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v.x[j] -= mean;
        square.x[j] = v.x[j] * v.x[j];
    }
    const float inv = rsqrtf(sum(square) / kDim + 1.0e-6F);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float y = fmaf(v.x[j] * inv, weight.x[j], bias.x[j]);
        v.x[j]        = __bfloat162float(__float2bfloat16_rn(y));
    }
}

// One warp per independently scaled row. BF16 values have only seven fraction bits.
// 448 = 1.75 * 2^8. The scale exponent advances exactly above fraction 96/128.
// For any nonzero subnormal quotient the reference's upward exponent rounding
// gives the smallest normal scale. Integer comparison also preserves tiny maxima.
__device__ __forceinline__ float encode(const Values& v, unsigned* dest) {
    unsigned peak = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { peak = max(peak, (__float_as_uint(v.x[i]) >> 16) & 0x7fffU); }
    peak                   = __reduce_max_sync(kFullWarpMask, peak);
    const int e            = max(1, static_cast<int>(peak >> 7) - 8 + ((peak & 127U) > 96U));
    const float reciprocal = peak ? __uint_as_float((254U - e) << 23) : 0.0F;
    unsigned packed        = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 pair =
            make_float2(__fmul_rn(v.x[2 * i], reciprocal), __fmul_rn(v.x[2 * i + 1], reciprocal));
        const unsigned codes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        packed |= codes << (16 * i);
    }
    dest[threadIdx.x % kWarpSize] = packed;
    return peak ? __uint_as_float(static_cast<unsigned>(e) << 23) : 0.0F;
}

template <bool Weighted>
__global__ void __launch_bounds__(kThreads)
    index_query_fp8_kernel(const uint2* q, const __nv_bfloat16* weights, int pitch, unsigned* codes,
                           float* factors) {
    const std::size_t t = blockIdx.x;
    const int h         = threadIdx.x / kWarpSize;
    const auto row      = t * kHeads + h;
    pdl::enter();
    const Values v    = load_four(q[t * kThreads + threadIdx.x]);
    const float scale = encode(v, codes + row * kWarpSize);
    if (threadIdx.x % kWarpSize == 0) {
        float factor = scale;
        if constexpr (Weighted) {
            const float w = __bfloat162float(weights[t * pitch + h]);
            factor        = __fmul_rn(__fmul_rn(w, scale), kWeightScale);
        }
        factors[row] = factor;
    }
}

template <bool Normalize>
__global__ void __launch_bounds__(kThreads)
    index_key_fp8_kernel(const uint2* keys, int pitch4, const uint2* weight, const uint2* bias,
                         const int* slots, unsigned* codes, float* scales, int columns,
                         std::size_t capacity) {
    const std::size_t t =
        static_cast<std::size_t>(blockIdx.x) * (kThreads / kWarpSize) + threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    pdl::enter();
    if (t >= columns) { return; }
    const int slot = slots[t];
    if (static_cast<std::size_t>(slot) >= capacity) { return; }
    Values v = load_four(keys[t * pitch4 + lane]);
    if constexpr (Normalize) { normalize(v, load_four(weight[lane]), load_four(bias[lane])); }
    const float scale = encode(v, codes + static_cast<std::size_t>(slot) * kWarpSize);
    if (lane == 0) { scales[slot] = scale; }
}

bool aligned(const Tensor& t, unsigned alignment) {
    return t.data && reinterpret_cast<std::uintptr_t>(t.data) % alignment == 0;
}

bool dense(const Tensor& t, DType type, int n, int m = 1, int h = 1, int pages = 1) {
    return aligned(t, type == DType::BF16 ? 8 : 4) && t.dtype == type && t.ne[0] == n &&
           t.ne[1] == m && t.ne[2] == h && t.ne[3] == pages && t.is_contiguous();
}

// Accept Tensor::slice(0,...) of the merged [132,T] projection without repacking.
int projection_pitch(const Tensor& t, int width, int columns) {
    if (!aligned(t, 8) || t.dtype != DType::BF16 || t.ne[0] != width || t.ne[1] != columns ||
        t.ne[2] != 1 || t.ne[3] != 1 || t.nb[0] != 2 ||
        (t.nb[1] != 2 * width && t.nb[1] != 2 * kMerged)) {
        throw std::invalid_argument("FP8 indexer: expected compact or merged BF16 projection");
    }
    return static_cast<int>(t.nb[1] / 2);
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("FP8 indexer: ") + cudaGetErrorString(error));
    }
}

} // namespace

void qsa_index_query_fp8(const Tensor& q, const Tensor* weights, Tensor& codes, Tensor& factors,
                         cudaStream_t stream) {
    const int columns = q.ne[2];
    if (columns <= 0 || !dense(q, DType::BF16, kDim, kHeads, columns) ||
        !dense(codes, DType::FP8_E4M3FN, kDim, kHeads, columns) ||
        !dense(factors, DType::FP32, kHeads, columns)) {
        throw std::invalid_argument("FP8 indexer: expected [128,4,T] queries and [4,T] factors");
    }
    const int pitch   = weights ? projection_pitch(*weights, kHeads, columns) : 0;
    const auto kernel = weights ? index_query_fp8_kernel<true> : index_query_fp8_kernel<false>;
    check(pdl::launch_consumer(
        {dim3(columns), dim3(kThreads), 0, stream}, kernel, static_cast<const uint2*>(q.data),
        weights ? static_cast<const __nv_bfloat16*>(weights->data) : nullptr, pitch,
        static_cast<unsigned*>(codes.data), static_cast<float*>(factors.data)));
}

void qsa_index_key_fp8(const Tensor& keys, const QsaIndexKeyNorm* norm, const Tensor& slots,
                       Tensor& codes, Tensor& scales, cudaStream_t stream) {
    const int columns = keys.ne[1], pages = codes.ne[3];
    if (columns <= 0 || pages <= 0 || !dense(slots, DType::I32, columns) ||
        !dense(codes, DType::FP8_E4M3FN, kDim, kPagedKVPageSize, 1, pages) ||
        !dense(scales, DType::FP32, 1, kPagedKVPageSize, 1, pages) ||
        (norm &&
         (!dense(norm->weight, DType::BF16, kDim) || !dense(norm->bias, DType::BF16, kDim)))) {
        throw std::invalid_argument("FP8 indexer: invalid key cache, slot map or norm");
    }
    const int pitch4    = projection_pitch(keys, kDim, columns) / 4;
    const auto kernel   = norm ? index_key_fp8_kernel<true> : index_key_fp8_kernel<false>;
    constexpr int warps = kThreads / kWarpSize;
    check(pdl::launch_consumer({dim3(1 + (columns - 1) / warps), dim3(kThreads), 0, stream}, kernel,
                               static_cast<const uint2*>(keys.data), pitch4,
                               norm ? static_cast<const uint2*>(norm->weight.data) : nullptr,
                               norm ? static_cast<const uint2*>(norm->bias.data) : nullptr,
                               static_cast<const int*>(slots.data),
                               static_cast<unsigned*>(codes.data), static_cast<float*>(scales.data),
                               columns, static_cast<std::size_t>(pages) * kPagedKVPageSize));
}

} // namespace infernix::ops
