#include "infernix/ops/latent_moe.h"

#include "core/pdl.cuh"
#include "ops/common/canonical_math.h"
#include "ops/lossless/cr_math.cuh"
#include "ops/lossless/noise_scalar.cuh"
#include "ops/lossless/wide.cuh"
#include "ops/offloaded_sparse_moe/cuda/latent_route.cuh"
#include "ops/offloaded_sparse_moe/cuda/passes.h"

#include <cuda_bf16.h>
#include <cmath>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr unsigned kWarp = 0xffffffffU;

using latent_route::rank_key;

// A column's route on 256 threads (latent_route.cuh), for calls of at most kNarrowRouteColumns columns. The native route only.
constexpr int kNarrowRouteColumns = 64;

__global__ void __launch_bounds__(latent_route::kThreads)
    narrow_route_kernel(const float* logits, const float* bias, float scale, int* ids, float* weights, float* gate) {
    __shared__ latent_route::Candidates candidates[1];
    pdl::enter();
    const int col = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x), lane = t % 32;
    float logit[2], offset[2], prob[1][2];
    unsigned key[1][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        logit[j]  = logits[static_cast<std::size_t>(col) * latent_route::kExperts + t + latent_route::kThreads * j];
        offset[j] = bias[t + latent_route::kThreads * j];
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        prob[0][j] = canon::sigmoid_c(logit[j]);
        key[0][j]  = rank_key(canon::add_rn(prob[0][j], offset[j]));
    }
    latent_route::first_ten(prob, key, 1, candidates);
    __syncthreads();
    if (t >= 32) { return; }
    int expert;
    float selected, sum;
    latent_route::merge(candidates[0], expert, selected, sum);
    if (lane < latent_route::kTop) {
        const std::size_t at = static_cast<std::size_t>(col) * latent_route::kTop + lane;
        ids[at]     = expert;
        weights[at] = canon::mul_rn(canon::div_rn(selected, sum), scale);
    }
    if (lane == 0) { gate[col] = 1.0F; }
}

template <bool Exact>
__global__ void sigmoid_route_kernel(const float* logits, const float* bias, int columns, float scale,
                                      int* ids, float* weights, float* gate) {
    pdl::enter();
    const unsigned lane = threadIdx.x % 32;
    const unsigned col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (col >= columns) { return; }
    float prob[16];
    unsigned key[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int id = lane + 32 * j;
        const float logit = logits[static_cast<std::size_t>(col) * 512 + id];
        if constexpr (Exact) { prob[j] = lossless::cr_sigmoid(logit); }
        else { prob[j] = canon::sigmoid_c(logit); }
        key[j] = rank_key(Exact ? lossless::add_n(prob[j], bias[id]) : canon::add_rn(prob[j], bias[id]));
    }
    float sum = 0, selected = 0;
    lossless::F32Sum denominator;
    if constexpr (Exact) { denominator.clear(); }
    int expert = 0;
#pragma unroll 1
    for (int r = 0; r < 10; ++r) {
        unsigned best[16], index[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            best[j] = key[j];
            index[j] = lane + 32 * j;
        }
#pragma unroll
        for (int size = 8; size; size >>= 1) {
#pragma unroll
            for (int j = 0; j < size; ++j) {
                const bool odd = best[2 * j + 1] > best[2 * j];
                index[j] = odd ? index[2 * j + 1] : index[2 * j];
                best[j] = odd ? best[2 * j + 1] : best[2 * j];
            }
        }
        const unsigned top = __reduce_max_sync(kWarp, best[0]);
        const unsigned id = __reduce_min_sync(kWarp, best[0] == top ? index[0] : 512U);
        float value = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (lane + j * 32 == id) {
                key[j] = 0;
                value = prob[j];
            }
        }
        value = __shfl_sync(kWarp, value, id & 31);
        if constexpr (Exact) { denominator.add(value); }
        else { sum = canon::add_rn(sum, value); }
        if (lane == r) {
            expert = id;
            selected = value;
        }
    }
    if (lane < 10) {
        if constexpr (Exact) { sum = denominator.result(); }
        const std::size_t offset = static_cast<std::size_t>(col) * 10 + lane;
        ids[offset] = expert;
        weights[offset] = Exact ? lossless::mul_n(lossless::div_n(selected, sum), scale)
                                : canon::mul_rn(canon::div_rn(selected, sum), scale);
    }
    if (!lane) { gate[col] = 1.0F; }
}

// ML5's routed branch casts the softcap to BF16 before squaring,
// unlike the dense branch. A BF16 square is exact in binary32 in
// the normal range. Products below it also round to zero in BF16
// unless representable to the needed precision.
__global__ void lossless_routed_relu2_kernel(const std::uint16_t* up, std::size_t elements, std::uint16_t* h) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) { return; }
    const float u = __uint_as_float(static_cast<unsigned>(up[i]) << 16);
    const float capped = u <= 0 ? 0.0F : lossless::mul_n(16.0F, lossless::cr_tanh(lossless::mul_n(u, 0.0625F)));
    const float r = __bfloat162float(__ushort_as_bfloat16(lossless::bf16_n(capped)));
    h[i] = lossless::bf16_n(lossless::mul_n(r, r));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) { x += __shfl_xor_sync(kWarp, x, d); }
    return x;
}

// 256 threads a column. Thread d owns positions d, d + 256 and d + 512,
// whose loads overlap. The sums keep 24 groups of 32 positions in order,
// so the bits do not depend on the mapping.
__global__ void __launch_bounds__(256) latent_stripes_kernel(const __nv_bfloat16* inputs, const float* weights,
                                                             const __nv_bfloat16* norm, MoeColumnMask mask,
                                                             __nv_bfloat16* out) {
    __shared__ float sums[24];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    __nv_bfloat16 gain[3]; // immutable, so before the wait; between the stores below each would wait for the one before it
#pragma unroll
    for (int s = 0; s < 3; ++s) { gain[s] = norm[d + 256 * s]; }
    pdl::enter();
    __nv_bfloat16* to = out + static_cast<std::size_t>(t) * 768 + d;
    if (mask.valid && t % mask.width >= mask.valid[t / mask.width]) {
#pragma unroll
        for (int s = 0; s < 3; ++s) { to[256 * s] = __float2bfloat16_rn(0); }
        return;
    }
    const float* weight = weights + static_cast<std::size_t>(t) * 10;
    const __nv_bfloat16* from = inputs + static_cast<std::size_t>(t) * 7680 + d;
    float x[3] = {0, 0, 0};
#pragma unroll
    for (int j = 0; j < 10; ++j) {
        const float w = weight[j];
        float v[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) { v[s] = __bfloat162float(from[768 * j + 256 * s]); }
#pragma unroll
        for (int s = 0; s < 3; ++s) { x[s] = __fmaf_rn(w, v[s], x[s]); }
    }
    const int lane = d % 32;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        x[s] = __bfloat162float(__float2bfloat16_rn(x[s]));
        const float ss = warp_sum(x[s] * x[s]);
        if (!lane) { sums[d / 32 + 8 * s] = ss; }
    }
    __syncthreads();
    const float total = warp_sum(lane < 24 ? sums[lane] : 0.0F);
    const float scale = rsqrtf(total / 768.0F + 1e-5F);
#pragma unroll
    for (int s = 0; s < 3; ++s) { to[256 * s] = __hmul(__float2bfloat16_rn(x[s] * scale), gain[s]); }
}

void require(const Tensor& x, DType type, int n, int columns) {
    const int alignment = type == DType::BF16 ? 2 : 4;
    if (!x.data || reinterpret_cast<std::uintptr_t>(x.data) % alignment || x.dtype != type ||
        columns <= 0 || x.ne[0] != n || x.ne[1] != columns || x.ne[2] != 1 || x.ne[3] != 1 || !x.is_contiguous()) {
        throw std::invalid_argument("invalid latent MoE operand");
    }
}

} // namespace

template <bool Exact>
static void route(const Tensor& logits, const Tensor& bias, float scale, MoeRouting& routing, cudaStream_t stream) {
    const int n = logits.ne[1];
    require(logits, DType::FP32, 512, n);
    require(bias, DType::FP32, 512, 1);
    require(routing.ids, DType::I32, 10, n);
    require(routing.weights, DType::FP32, 10, n);
    require(routing.shared_gate, DType::FP32, n, 1);
    if (!std::isfinite(scale) || scale <= 0) { throw std::invalid_argument("invalid routed scale"); }
    if (!Exact && n <= kNarrowRouteColumns) {
        const auto launched = pdl::launch_consumer({dim3(n), dim3(latent_route::kThreads), 0, stream}, narrow_route_kernel,
            static_cast<const float*>(logits.data), static_cast<const float*>(bias.data), scale, static_cast<int*>(routing.ids.data),
            static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data));
        if (launched != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(launched)); }
        return;
    }
    const pdl::LaunchConfig config{dim3((unsigned(n) + 3) / 4), dim3(128), 0, stream};
    const auto error = pdl::launch_consumer(config, sigmoid_route_kernel<Exact>, static_cast<const float*>(logits.data),
        static_cast<const float*>(bias.data), n, scale, static_cast<int*>(routing.ids.data),
        static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data));
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

void moe_route_sigmoid(const Tensor& logits, const Tensor& bias, float scale, MoeRouting& routing, cudaStream_t stream) {
    route<false>(logits, bias, scale, routing, stream);
}

void lossless_moe_route_sigmoid(const Tensor& logits, const Tensor& bias, float scale, MoeRouting& routing,
                                cudaStream_t stream) {
    route<true>(logits, bias, scale, routing, stream);
}

void latent_combine_norm(const Tensor& experts, const MoeRouting& routing, const Tensor& weight,
                         Tensor& out, cudaStream_t stream) {
    const int n = out.ne[1];
    if (n <= 0 || n > 2147483647 / 10 ||
        (routing.mask.valid && (routing.mask.width < 1 || n % routing.mask.width))) {
        throw std::invalid_argument("invalid latent MoE column count or mask");
    }
    require(experts, DType::BF16, 768, 10 * n);
    require(routing.weights, DType::FP32, 10, n);
    require(weight, DType::BF16, 768, 1);
    require(out, DType::BF16, 768, n);
    const pdl::LaunchConfig config{dim3(n), dim3(256), 0, stream};
    const auto error = pdl::launch_consumer(config, latent_stripes_kernel, static_cast<const __nv_bfloat16*>(experts.data),
        static_cast<const float*>(routing.weights.data), static_cast<const __nv_bfloat16*>(weight.data),
        routing.mask, static_cast<__nv_bfloat16*>(out.data));
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

void moe_pass::lossless_routed_relu2(const std::uint16_t* up, std::size_t elements, std::uint16_t* h,
                                      cudaStream_t stream) {
    lossless_routed_relu2_kernel<<<static_cast<unsigned>((elements + 255) / 256), 256, 0, stream>>>(up, elements, h);
}

} // namespace infernix::ops

INFERNIX_LOSSLESS_NOISE_UNIT(latent)
