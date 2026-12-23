#include "infernix/ops/wide_residual.h"
#include "infernix/ops/direction_cut.h"

#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int kWidth   = 3072;
constexpr int kThreads = kWidth / 8;
constexpr int kWarps   = kThreads / 32;
constexpr float kEps   = 1.0e-5F;

// The vector member keeps the global transactions 128 bits wide. An aligned
// array of four BF16 pairs alone is scalarized into four strided loads by nvcc.
struct Pack {
    uint4 raw;

    __device__ __forceinline__ __nv_bfloat162& pair(int i) {
        return reinterpret_cast<__nv_bfloat162*>(&raw)[i];
    }
};

static_assert(sizeof(Pack) == 16);

enum class Action { Expand, Read, Update, AddUpdate };

struct Read {
    float mix[3];
    const Pack* weight;
    Pack* output;
};

__device__ __forceinline__ __nv_bfloat162 broadcast(std::uint16_t bits) {
    return __bfloat162bfloat162(__ushort_as_bfloat16(bits));
}

// Fixed tree for one column. Each warp finishes the same 12 partials (twice, once
// per half warp), so all lanes receive the scale after just one CTA barrier.
template <int N, bool Norm = true>
__device__ __forceinline__ void reduce_columns(float (&sums)[N]) {
    __shared__ float partial[N][kWarps];
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int r = 0; r < N; ++r) {
#pragma unroll
        for (int d = 16; d; d >>= 1) { sums[r] += __shfl_down_sync(0xffffffff, sums[r], d); }
        if (lane == 0) { partial[r][threadIdx.x / 32] = sums[r]; }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < N; ++r) {
        const int i = lane % 16;
        float v     = i < kWarps ? partial[r][i] : 0.0F;
#pragma unroll
        for (int d = 8; d; d >>= 1) { v += __shfl_xor_sync(0xffffffff, v, d, 16); }
        if constexpr (Norm) { sums[r] = rsqrtf(v / kWidth + kEps); }
        else { sums[r] = v; }
    }
}

template <Action A, int N, bool Ablate>
__device__ __forceinline__ void boundary(Pack* streams, const Pack* input, const Pack* extra,
                                         WideResidualWrite write, Read first, Read second, DirectionCut cut) {
    const std::size_t col  = blockIdx.x;
    const std::size_t at   = col * kThreads + threadIdx.x;
    const std::size_t base = col * (3 * kThreads) + threadIdx.x;
    const Read reads[]     = {first, second};

    // Every read goes out before the first write, which the compiler would not move one across; the norm weights, immutable, before the wait.
    Pack weights[N];
#pragma unroll
    for (int r = 0; r < N; ++r) { weights[r] = reads[r].weight[threadIdx.x]; }
    pdl::enter();
    Pack u, v, x[3];
    if constexpr (A != Action::Read) { u = input[at]; }
    if constexpr (A == Action::AddUpdate) { v = extra[at]; }
    if constexpr (A != Action::Expand) {
#pragma unroll
        for (int s = 0; s < 3; ++s) { x[s] = streams[base + s * kThreads]; }
    }
    if constexpr (A == Action::AddUpdate) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { u.pair(i) = __hadd2_rn(u.pair(i), v.pair(i)); }
    }

    float2 corrected[4];
    if constexpr (Ablate) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { corrected[i] = __bfloat1622float2(u.pair(i)); }
        if (!cut.lane_on || cut.lane_on[cut.slots[col / cut.width]]) {
            const auto* direction = reinterpret_cast<const float4*>(cut.direction) + threadIdx.x * 2;
            float2 d[4];
            float dot[1]{};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 v = direction[i];
                d[2 * i] = {v.x, v.y};
                d[2 * i + 1] = {v.z, v.w};
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot[0] += d[i].x * corrected[i].x + d[i].y * corrected[i].y;
            }
            reduce_columns<1, false>(dot);
            const float amount = -cut.alpha * dot[0];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                corrected[i].x = __fmaf_rn(amount, d[i].x, corrected[i].x);
                corrected[i].y = __fmaf_rn(amount, d[i].y, corrected[i].y);
            }
        }
    }

#pragma unroll
    for (int s = 0; s < 3; ++s) {
        if constexpr (A == Action::Expand) { x[s] = u; }
        if constexpr (A == Action::Update || A == Action::AddUpdate) {
            const auto retention = broadcast(write.retention[s]);
            const float scale    = __bfloat162float(__ushort_as_bfloat16(write.scale[s]));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // Native addcmul sees the already rounded retained stream and adds the exact product in FP32
                // before its BF16 cast. A BF16 FMA rounds once instead and differs where FP32 lands on a midpoint.
                const float2 retained = __bfloat1622float2(__hmul2_rn(x[s].pair(i), retention));
                const float2 update   = Ablate ? corrected[i] : __bfloat1622float2(u.pair(i));
                x[s].pair(i)          = __floats2bfloat162_rn(__fmaf_rn(update.x, scale, retained.x),
                                                              __fmaf_rn(update.y, scale, retained.y));
            }
        }
        if constexpr (A != Action::Read) { streams[base + s * kThreads] = x[s]; }
    }

    Pack z[N];
    float sums[N] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 dot[N] = {};
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float2 v = __bfloat1622float2(x[s].pair(i));
#pragma unroll
            for (int r = 0; r < N; ++r) {
                dot[r].x += v.x * reads[r].mix[s];
                dot[r].y += v.y * reads[r].mix[s];
            }
        }
#pragma unroll
        for (int r = 0; r < N; ++r) {
            z[r].pair(i)   = __float22bfloat162_rn(dot[r]);
            const float2 v = __bfloat1622float2(z[r].pair(i));
            sums[r] += v.x * v.x + v.y * v.y;
        }
    }
    reduce_columns(sums);
#pragma unroll
    for (int r = 0; r < N; ++r) {
        Pack out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v    = __bfloat1622float2(z[r].pair(i));
            const auto normed = __floats2bfloat162_rn(v.x * sums[r], v.y * sums[r]);
            out.pair(i)       = __hmul2_rn(normed, weights[r].pair(i));
        }
        reads[r].output[at] = out;
    }
}

template <Action A, int N>
__global__ void __launch_bounds__(kThreads, 2)
    wide_residual_kernel(Pack* streams, const Pack* input, const Pack* extra,
                         WideResidualWrite write, Read first, Read second) {
    boundary<A, N, false>(streams, input, extra, write, first, second, {});
}

template <Action A, int N>
__global__ void __launch_bounds__(kThreads, 2)
    cut_boundary_kernel(Pack* streams, const Pack* input, const Pack* extra,
                        WideResidualWrite write, Read first, Read second, DirectionCut cut) {
    boundary<A, N, true>(streams, input, extra, write, first, second, cut);
}

template <int N>
__global__ void mtp_norm_kernel(const Pack* first, const Pack* weight, const Pack* second,
                                const Pack* second_weight, Pack* out) {
    pdl::enter();
    const auto row = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const bool other = blockIdx.y != 0;
    auto src = (other ? second : first)[row];
    auto gain = (other ? second_weight : weight)[threadIdx.x];
    float sum[1] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(src.pair(i));
        sum[0] += v.x * v.x + v.y * v.y;
    }
    reduce_columns(sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(src.pair(i));
        src.pair(i) = __hmul2_rn(__floats2bfloat162_rn(v.x * sum[0], v.y * sum[0]), gain.pair(i));
    }
    out[(static_cast<std::size_t>(blockIdx.x) * N + blockIdx.y) * kThreads + threadIdx.x] = src;
}

// residual_add's rounding: the FP32 sum, then one cast.
__device__ __forceinline__ __nv_bfloat162 rounded_sum(__nv_bfloat162 a, __nv_bfloat162 b) {
    const float2 x = __bfloat1622float2(a), y = __bfloat1622float2(b);
    return __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
}

template <bool Extra>
__global__ void mtp_add_norm_kernel(const Pack* update, const Pack* extra, Pack* residual, const Pack* weight,
                                    Pack* out) {
    pdl::enter();
    const auto row = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    Pack x = residual[row], u = update[row], gain = weight[threadIdx.x];
    if constexpr (Extra) {
        Pack v = extra[row];
#pragma unroll
        for (int i = 0; i < 4; ++i) { u.pair(i) = rounded_sum(v.pair(i), u.pair(i)); }
    }
    float sum[1] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x.pair(i) = rounded_sum(x.pair(i), u.pair(i));
        const float2 v = __bfloat1622float2(x.pair(i));
        sum[0] += v.x * v.x + v.y * v.y;
    }
    residual[row] = x;
    reduce_columns(sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(x.pair(i));
        x.pair(i) = __hmul2_rn(__floats2bfloat162_rn(v.x * sum[0], v.y * sum[0]), gain.pair(i));
    }
    out[row] = x;
}

Pack* checked(const Tensor& t, int rows, int columns) {
    if (!t.data || reinterpret_cast<std::uintptr_t>(t.data) % alignof(Pack) ||
        t.dtype != DType::BF16 || t.ne[0] != rows || t.ne[1] != columns || columns <= 0 ||
        t.ne[2] != 1 || t.ne[3] != 1 || !t.is_contiguous()) {
        throw std::invalid_argument(
            "wide_residual: expected aligned contiguous BF16 tensor of matching shape");
    }
    return static_cast<Pack*>(t.data);
}

Read prepare(const WideResidualRead& read, int columns) {
    Read result{};
    for (int s = 0; s < 3; ++s) {
        result.mix[s] = __bfloat162float(__ushort_as_bfloat16(read.mix[s]));
    }
    result.weight = checked(read.weight, kWidth, 1);
    result.output = checked(read.output, kWidth, columns);
    return result;
}

template <Action A, bool Ablate = false>
void launch(const Tensor& streams, WideResidualWrite write, const Tensor* input,
            const Tensor* extra, const WideResidualRead& first, const WideResidualRead* second,
            cudaStream_t stream, DirectionCut cut = {}) {
    const int columns = streams.ne[1];
    Pack* x           = checked(streams, 3 * kWidth, columns);
    const Pack* u     = input ? checked(*input, kWidth, columns) : nullptr;
    const Pack* v     = extra ? checked(*extra, kWidth, columns) : nullptr;
    const Read a      = prepare(first, columns);
    const Read b      = second ? prepare(*second, columns) : Read{};
    const pdl::LaunchConfig config{dim3(columns), dim3(kThreads), 0, stream};
    cudaError_t error;
    if constexpr (Ablate) {
        const auto kernel = second ? cut_boundary_kernel<A, 2> : cut_boundary_kernel<A, 1>;
        error = pdl::launch_consumer(config, kernel, x, u, v, write, a, b, cut);
    } else {
        const auto kernel = second ? wide_residual_kernel<A, 2> : wide_residual_kernel<A, 1>;
        error = pdl::launch_consumer(config, kernel, x, u, v, write, a, b);
    }
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

} // namespace

void mtp_normalize(const Tensor& first, const Tensor& weight, const Tensor* second,
                   const Tensor* second_weight, Tensor& out, cudaStream_t stream) {
    if (bool(second) != bool(second_weight)) { throw std::invalid_argument("incomplete MTP norm pair"); }
    const int n = first.ne[1], count = second ? 2 : 1;
    const auto* x = checked(first, kWidth, n);
    const auto* w = checked(weight, kWidth, 1);
    const auto* y = second ? checked(*second, kWidth, n) : nullptr;
    const auto* v = second ? checked(*second_weight, kWidth, 1) : nullptr;
    auto* result = checked(out, kWidth * count, n);
    const auto kernel = second ? mtp_norm_kernel<2> : mtp_norm_kernel<1>;
    const pdl::LaunchConfig config{dim3(n, count), dim3(kThreads), 0, stream};
    const auto error = pdl::launch_consumer(config, kernel, x, w, y, v, result);
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

void mtp_add_normalize(const Tensor& update, const Tensor* extra, Tensor& residual, const Tensor& weight,
                       Tensor& out, cudaStream_t stream) {
    const int n = update.ne[1];
    const auto* u = checked(update, kWidth, n);
    const auto* e = extra ? checked(*extra, kWidth, n) : nullptr;
    auto* x = checked(residual, kWidth, n);
    const auto* w = checked(weight, kWidth, 1);
    auto* result = checked(out, kWidth, n);
    const auto kernel = extra ? mtp_add_norm_kernel<true> : mtp_add_norm_kernel<false>;
    const pdl::LaunchConfig config{dim3(n), dim3(kThreads), 0, stream};
    const auto error = pdl::launch_consumer(config, kernel, u, e, x, w, result);
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

void wide_residual_expand(const Tensor& embedding, Tensor& streams, const WideResidualRead& first,
                          const WideResidualRead* second, cudaStream_t stream) {
    launch<Action::Expand>(streams, {}, &embedding, nullptr, first, second, stream);
}

void wide_residual_read(const Tensor& streams, const WideResidualRead& first,
                        const WideResidualRead* second, cudaStream_t stream) {
    launch<Action::Read>(streams, {}, nullptr, nullptr, first, second, stream);
}

void wide_residual_boundary(Tensor& streams, const WideResidualWrite& write, const Tensor& update,
                            const Tensor* extra, const WideResidualRead& first,
                            const WideResidualRead* second, cudaStream_t stream) {
    if (extra) {
        launch<Action::AddUpdate>(streams, write, &update, extra, first, second, stream);
    } else {
        launch<Action::Update>(streams, write, &update, nullptr, first, second, stream);
    }
}

void wide_residual_cut_boundary(Tensor& streams, const WideResidualWrite& write, const Tensor& update,
                                const Tensor* extra, const WideResidualRead& first,
                                const WideResidualRead* second, const DirectionCut& cut, cudaStream_t stream) {
    if (!cut.active()) { return wide_residual_boundary(streams, write, update, extra, first, second, stream); }
    if (!(cut.alpha > 0 && cut.alpha <= 4) || reinterpret_cast<std::uintptr_t>(cut.direction) % 16 ||
        (cut.lane_on && (!cut.slots || cut.width <= 0 || streams.ne[1] % cut.width))) {
        throw std::invalid_argument("invalid wide residual direction cut");
    }
    if (extra) {
        launch<Action::AddUpdate, true>(streams, write, &update, extra, first, second, stream, cut);
    } else {
        launch<Action::Update, true>(streams, write, &update, nullptr, first, second, stream, cut);
    }
}

} // namespace infernix::ops
