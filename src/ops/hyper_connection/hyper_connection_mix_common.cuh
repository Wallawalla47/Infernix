#pragma once

// What the fused routes of hyper_connection_mix share (hyper_connection_mix_fused.cu, hyper_connection_mix_mma.cu). Private to
// the Op.

#include "ops/hyper_connection/hyper_connection_mix_fused.h"

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/ggml/ggml_a8.h"
#include "ops/ggml/ggml_dp4a.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail::hc_mix {

namespace cg = cooperative_groups;
namespace a8 = ggml::a8;
using bf16   = __nv_bfloat16;

inline constexpr int kStreams = 4;
// The hidden widths the route serves (Qwen3.8-Flash-Next's 2560, Qwen4-35B-A3B's 2048): every kernel and launch
// below takes it as its template parameter kHidden.
constexpr bool registered_hidden(int hidden) { return hidden == 2560 || hidden == 2048; }

inline void check_launch(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hyper_connection_mix ") + what + ": " + cudaGetErrorString(error));
    }
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

// The norm weight w is BF16, or FP32 (NVIDIA FP4-Local's trained norms); every kernel forms 1 + w in
// FP32 from the represented value.
__device__ __forceinline__ float norm_value(bf16 w) { return __bfloat162float(w); }
__device__ __forceinline__ float norm_value(float w) { return w; }

__device__ __forceinline__ void bf16x8_bits_to_floats(const uint4& bits, float (&v)[8]) {
    const float2 a = bf16x2_bits_to_float2(bits.x), b = bf16x2_bits_to_float2(bits.y);
    const float2 c = bf16x2_bits_to_float2(bits.z), d = bf16x2_bits_to_float2(bits.w);
    v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y, v[4] = c.x, v[5] = c.y, v[6] = d.x, v[7] = d.y;
}

// Eight consecutive norm weights as the v4 kernels stage them: one 16-byte vector of BF16 words, or
// two of FP32 words.
template <class Norm>
struct NormGroup;

template <>
struct NormGroup<bf16> {
    uint4 bits;
    __device__ static NormGroup load(const bf16* p) { return {load_ldg<uint4>(p)}; }
    __device__ static NormGroup zero() { return {make_uint4(0U, 0U, 0U, 0U)}; }
    __device__ void floats(float (&w)[8]) const { bf16x8_bits_to_floats(bits, w); }
};

template <>
struct NormGroup<float> {
    float4 low, high;
    __device__ static NormGroup load(const float* p) { return {load_ldg<float4>(p), load_ldg<float4>(p + 4)}; }
    __device__ static NormGroup zero() { return {make_float4(0.F, 0.F, 0.F, 0.F), make_float4(0.F, 0.F, 0.F, 0.F)}; }
    __device__ void floats(float (&w)[8]) const {
        w[0] = low.x, w[1] = low.y, w[2] = low.z, w[3] = low.w, w[4] = high.x, w[5] = high.y, w[6] = high.z,
        w[7] = high.w;
    }
};

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    return value;
}

__device__ __forceinline__ float half_bits_to_float(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// x's 8-bit copy (null: none): column t's words at words + t * stride (ggml_linear_a8's layout; slice sums with
// `sums`).
struct UpA8Columns {
    std::int32_t* words = nullptr;
    int stride          = 0;
    int sums            = 0;
};

// The up collapse's last step with x's 8-bit copy: the 16 threads of column `te` (a half-warp) hold half blockIdx.x % 2 of the
// 32-element slice blockIdx.x / 2 (`out`: feature `fe` of the half; `live`: the call has the column), quantized as
// ggml_linear_a8's encode_kernel quantizes the slice (the same key, scale, codes and code sum, so the same words). The two CTAs
// of a slice are a cluster and exchange the halves' maxima and code sums through each other's `partner_key` and `partner_sum`
// (one entry a column). Every thread calls this, and the kernel arrived at the cluster barrier when it started (the first wait
// below pairs with it: the other CTA's shared memory is written only once it runs).
template <int kHidden>
__device__ __forceinline__ void write_a8_copy(bf16 out, int te, int fe, bool live, const UpA8Columns& a8_columns,
                                              unsigned* partner_key, int* partner_sum) {
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned half_of    = cluster.block_rank();
    const auto bits           = __bfloat16_as_ushort(out);
    unsigned key              = bits & 0x7FFFU;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) { key = max(key, __shfl_xor_sync(0xFFFFFFFFU, key, o)); }
    asm volatile("barrier.cluster.wait.aligned;" : : : "memory"); // both CTAs of the cluster have started
    if (live && fe == 0) { *cluster.map_shared_rank(&partner_key[te], half_of ^ 1U) = key; }
    cluster.sync();
    if (live) { key = max(key, partner_key[te]); }
    const a8::SliceScale sc = a8::slice_scale(key);
    const int code          = live ? a8::code(bits, sc.inv) : 0;
    const int c1 = __shfl_down_sync(0xFFFFFFFFU, code, 1), c2 = __shfl_down_sync(0xFFFFFFFFU, code, 2),
              c3 = __shfl_down_sync(0xFFFFFFFFU, code, 3);
    int sum = code;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
    const int slice      = static_cast<int>(blockIdx.x) / 2;
    std::int32_t* column = a8_columns.words + static_cast<std::int64_t>(te) * a8_columns.stride;
    if (live && (fe & 3) == 0) {
        column[slice * a8::kSliceWords + static_cast<int>(half_of) * 4 + fe / 4] = ggml::fast::pack4(code, c1, c2, c3);
    }
    if (live && fe == 0 && half_of == 1) { *cluster.map_shared_rank(&partner_sum[te], 0U) = sum; }
    cluster.sync(); // no access to the other CTA's shared memory follows
    if (live && fe == 0 && half_of == 0) {
        reinterpret_cast<float*>(column + a8::scales_offset(kHidden))[slice] = sc.d;
        if (a8_columns.sums != 0) { column[a8::sums_offset(kHidden) + slice] = sum + partner_sum[te]; }
    }
}

inline bool q8_rowsplit(const Weight& w) noexcept {
    return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit && w.qdata != nullptr &&
           w.scales != nullptr && w.padded_shape[1] % 128 == 0 && w.padded_shape[1] >= w.k;
}

// BF16 packed at load (core/weight.h P12Rows).
inline bool bf16_p12(const Weight& w) noexcept {
    return w.qtype == QType::BF16_P12 && w.layout == QuantLayout::P12Rows && w.qdata != nullptr && w.qhigh != nullptr &&
           w.scales != nullptr && w.escapes != nullptr && w.k % 8 == 0;
}

} // namespace infernix::ops::detail::hc_mix
