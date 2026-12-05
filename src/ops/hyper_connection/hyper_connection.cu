#include "infernix/ops/hyper_connection.h"

#include "ops/hyper_connection/hyper_connection_mix_fused.h"
#include "ops/hyper_connection/hyper_connection_prefill.h"
#include "ops/hyper_connection/hyper_connection_up_collapse.h"
#include "ops/linear/bf16_p12/bf16_p12_dispatch.h"

#include "core/grid_rows.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("hyper_connection: ") + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hyper_connection ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

bool contiguous_2d(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[2] == 1 && t.ne[3] == 1;
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < blockDim.x / 32; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

// One CTA per (stream, column), each row of CTAs every gridDim.y-th column (core/grid_rows.h). Each
// thread loads its elements d = tid, tid + 256, ... and their weights before any arithmetic (one
// memory round trip instead of two serial passes) and keeps the same per-thread order and block
// reduction.
constexpr int kNormPerThread = 16; // hidden <= 4096

__device__ __forceinline__ float norm_value(bf16 w) { return __bfloat162float(w); }
__device__ __forceinline__ float norm_value(float w) { return w; }

// The norm weights are BF16, or FP32 (NVIDIA FP4-Local's trained norms).
template <class Norm>
__global__ void __launch_bounds__(kThreads) norm_kernel(const bf16* __restrict__ residual,
                                                      const Norm* __restrict__ weight, int hidden,
                                                      int width, int columns, float eps, bf16* __restrict__ out) {
    __shared__ float scratch[kThreads / 32];
    const int s   = blockIdx.x;
    const Norm* w = weight + static_cast<std::size_t>(s) * hidden;
    Norm ws[kNormPerThread];
#pragma unroll
    for (int i = 0; i < kNormPerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (d < hidden) { ws[i] = w[d]; }
    }
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const bf16* x = residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
        bf16* y       = out + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
        bf16 xs[kNormPerThread];
#pragma unroll
        for (int i = 0; i < kNormPerThread; ++i) {
            const int d = threadIdx.x + i * kThreads;
            if (d < hidden) { xs[i] = x[d]; }
        }
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kNormPerThread; ++i) {
            if (threadIdx.x + i * kThreads < hidden) {
                const float v = __bfloat162float(xs[i]);
                sum += v * v;
            }
        }
        const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int i = 0; i < kNormPerThread; ++i) {
            const int d = threadIdx.x + i * kThreads;
            if (d < hidden) { y[d] = __float2bfloat16_rn(__bfloat162float(xs[i]) * inv * (1.0F + norm_value(ws[i]))); }
        }
    }
}

// The mix's grouped RMSNorm (norm_kernel) of one residual column held by a CTA of kThreads threads, thread x owning
// d = x + kThreads i of every stream as norm_kernel's one-stream CTAs own them: the caller stores each updated value and
// accumulates each stream's per-thread sum of squares in norm_kernel's order; this reduces the sums in its order (warp
// butterfly, then the warps' sums in warp order), reads back the values the thread itself stored (holding them in
// registers left one CTA an SM) and writes the normalized streams with norm_kernel's expression.
constexpr int kHcColumnNormThreads    = 256;
constexpr int kHcColumnNormMaxStreams = 4;




// `sums[s]`: this thread's sum of squares of stream s's updated values, which it stored at column[s * H + d];
// `scratch`: shared [kHcColumnNormMaxStreams][kHcColumnNormThreads / 32]; `normalized`: the column's [S * H] output.
template <int PerThread, class Norm>
__device__ __forceinline__ void hc_column_norm(const __nv_bfloat16* column, const Norm* __restrict__ weight,
                                               const float (&sums)[kHcColumnNormMaxStreams], int streams, int hidden,
                                               float eps, float (*scratch)[kHcColumnNormThreads / 32],
                                               __nv_bfloat16* __restrict__ normalized) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int s = 0; s < kHcColumnNormMaxStreams; ++s) {
        if (s < streams) {
            float sum = sums[s];
            for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset); }
            if (lane == 0) { scratch[s][warp] = sum; }
        }
    }
    __syncthreads();
    for (int s = 0; s < streams; ++s) {
        float total = 0.0F;
        for (int w = 0; w < kHcColumnNormThreads / 32; ++w) { total += scratch[s][w]; }
        const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int i = 0; i < PerThread; ++i) {
            const int d = threadIdx.x + i * kHcColumnNormThreads;
            if (d < hidden) {
                const std::size_t at = static_cast<std::size_t>(s) * hidden + d;
                normalized[at] = __float2bfloat16_rn(__bfloat162float(column[at]) * inv * (1.0F + norm_value(weight[at])));
            }
        }
    }
}


// inject_kernel's update of one column's streams, then norm_kernel's norm of the updated streams with the next mixer's
// weight: one CTA per column, thread x owning elements d = x, x + 256, ... of every stream, as norm_kernel's CTAs of one
// stream own them, so each stream's sum of squares runs in norm_kernel's per-thread order and block reduction (the
// streams' reductions batched through one barrier). A stream's loads issue before its arithmetic.
constexpr int kInjectNormMaxStreams = kHcColumnNormMaxStreams;
static_assert(kHcColumnNormThreads == kThreads, "the column norm's CTAs are norm_kernel's");

template <class Norm, int PerThread>
__global__ void __launch_bounds__(kThreads) inject_norm_kernel(const bf16* __restrict__ y, const float* __restrict__ inject,
                                                             const Norm* __restrict__ weight, int hidden, int streams,
                                                             float eps, bf16* __restrict__ residual,
                                                             bf16* __restrict__ out) {
    __shared__ float scratch[kInjectNormMaxStreams][kThreads / 32];
    const int t = blockIdx.x;
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    bf16* column            = residual + static_cast<std::size_t>(t) * width;
    float ys[PerThread];
    float sums[kInjectNormMaxStreams] = {};
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (d < hidden) { ys[i] = __bfloat162float(y[static_cast<std::size_t>(t) * hidden + d]); }
    }
#pragma unroll
    for (int s = 0; s < kInjectNormMaxStreams; ++s) {
        if (s < streams) {
            const float a = inject[static_cast<std::size_t>(t) * streams + s];
            bf16 rs[PerThread];
#pragma unroll
            for (int i = 0; i < PerThread; ++i) {
                const int d = threadIdx.x + i * kThreads;
                if (d < hidden) { rs[i] = column[static_cast<std::size_t>(s) * hidden + d]; }
            }
            float sum = 0.0F;
#pragma unroll
            for (int i = 0; i < PerThread; ++i) {
                const int d = threadIdx.x + i * kThreads;
                if (d < hidden) {
                    const bf16 r = __float2bfloat16_rn(__bfloat162float(rs[i]) + a * ys[i]);
                    column[static_cast<std::size_t>(s) * hidden + d] = r;
                    const float v = __bfloat162float(r);
                    sum += v * v;
                }
            }
            sums[s] = sum;
        }
    }
    hc_column_norm<PerThread>(column, weight, sums, streams, hidden, eps, scratch,
                                      out + static_cast<std::size_t>(t) * width);
}

__global__ void gates_kernel(const bf16* __restrict__ z, int rows, int rank, int streams, int columns,
                             bf16* __restrict__ mix, float* __restrict__ inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) { return; }
    const float scale = 1.0F / static_cast<float>(streams);
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const float v = __bfloat162float(z[static_cast<std::size_t>(t) * rows + i]) * scale;
        if (i < rank) {
            mix[static_cast<std::size_t>(t) * rank + i] = __float2bfloat16_rn(v * sigmoidf(v));
        } else if (inject != nullptr) {
            inject[static_cast<std::size_t>(t) * streams + (i - rank)] = 2.0F * sigmoidf(v);
        }
    }
}

// gates_kernel over z's rows from two projections: the rank mix rows from z_mix [rank, T], the S injection rows
// from z_inject [S, T] (a hyper-connection whose injection rows are their own projection).
__global__ void gates_split_kernel(const bf16* __restrict__ z_mix, const bf16* __restrict__ z_inject, int rank,
                                   int streams, int columns, bf16* __restrict__ mix, float* __restrict__ inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank + streams) { return; }
    const float scale = 1.0F / static_cast<float>(streams);
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        if (i < rank) {
            const float v = __bfloat162float(z_mix[static_cast<std::size_t>(t) * rank + i]) * scale;
            mix[static_cast<std::size_t>(t) * rank + i] = __float2bfloat16_rn(v * sigmoidf(v));
        } else {
            const float v = __bfloat162float(z_inject[static_cast<std::size_t>(t) * streams + (i - rank)]) * scale;
            inject[static_cast<std::size_t>(t) * streams + (i - rank)] = 2.0F * sigmoidf(v);
        }
    }
}

__global__ void collapse_kernel(const bf16* __restrict__ logits, const bf16* __restrict__ normalized,
                                int hidden, int streams, int columns, bf16* __restrict__ out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        float sum = 0.0F;
        for (int s = 0; s < streams; ++s) {
            const std::size_t i = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
            sum += sigmoidf(__bfloat162float(logits[i])) * __bfloat162float(normalized[i]);
        }
        out[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(sum / static_cast<float>(streams));
    }
}

__global__ void inject_kernel(const bf16* __restrict__ y, const float* __restrict__ inject, int hidden,
                              int streams, int columns, bf16* __restrict__ residual) {
    // A programmatic dependent; its small grid lets the next mixer launch and fetch its weights at once.
    pdl::enter();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const float v = __bfloat162float(y[static_cast<std::size_t>(t) * hidden + d]);
        for (int s = 0; s < streams; ++s) {
            bf16& r = residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d];
            r       = __float2bfloat16_rn(__bfloat162float(r) + inject[static_cast<std::size_t>(t) * streams + s] * v);
        }
    }
}

__global__ void expand_kernel(const bf16* __restrict__ x, int hidden, int streams, int columns,
                              bf16* __restrict__ residual) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const bf16 v = x[static_cast<std::size_t>(t) * hidden + d];
        for (int s = 0; s < streams; ++s) {
            residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d] = v;
        }
    }
}

// out column t (row pitch `pitch` elements) = the mean of the streams, summed in stream order.
__global__ void stream_mean_kernel(const bf16* __restrict__ residual, int hidden, int streams, int columns,
                                   std::int64_t pitch, bf16* __restrict__ out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const bf16* column = residual + static_cast<std::size_t>(t) * width + d;
        float sum          = 0.0F;
        for (int s = 0; s < streams; ++s) { sum += __bfloat162float(column[static_cast<std::size_t>(s) * hidden]); }
        out[static_cast<std::size_t>(t) * pitch + d] = __float2bfloat16_rn(sum / static_cast<float>(streams));
    }
}

// hyper_connection_normed_stream_mean: one CTA per column, thread v owning elements 8v..8v+7 of every stream (a
// 16-byte load each), so the column is read once; the per-stream sums of squares reduce in warp then warp order.
constexpr int kNormedMeanMaxStreams = 8;

// Element i (a constant 0..7) of eight packed BF16 values, as FP32: a BF16 is the top half of its FP32, so this is
// __bfloat162float's value. Reading the vector by shifts instead of through a pointer to it keeps the per-stream
// vectors in registers (the pointer put all eight in local memory: 104 bytes of stack, 27 local loads).
__device__ __forceinline__ float bf16_element(const uint4& v, int i) {
    const unsigned word = i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w;
    return __uint_as_float((i & 1) != 0 ? word & 0xFFFF0000U : word << 16);
}

__device__ __forceinline__ void load8(const bf16* w, float (&out)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(w);
    const bf16* e = reinterpret_cast<const bf16*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = __bfloat162float(e[i]); }
}

__device__ __forceinline__ void load8(const float* w, float (&out)[8]) {
    const float4 a = reinterpret_cast<const float4*>(w)[0], b = reinterpret_cast<const float4*>(w)[1];
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w, out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

template <class Norm>
__global__ void __launch_bounds__(1024) normed_stream_mean_kernel(const bf16* __restrict__ residual,
                                                                  const Norm* __restrict__ weight, int hidden,
                                                                  int streams, float eps, bf16* __restrict__ out) {
    __shared__ float partial[kNormedMeanMaxStreams][32];
    __shared__ float inv[kNormedMeanMaxStreams];
    const int v = threadIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool active = v < hidden / 8;
    const bf16* column = residual + static_cast<std::size_t>(blockIdx.x) * streams * hidden + static_cast<std::size_t>(v) * 8;
    uint4 xs[kNormedMeanMaxStreams];
#pragma unroll
    for (int s = 0; s < kNormedMeanMaxStreams; ++s) {
        xs[s] = make_uint4(0, 0, 0, 0);
        if (s < streams && active) { xs[s] = *reinterpret_cast<const uint4*>(column + static_cast<std::size_t>(s) * hidden); }
    }
#pragma unroll
    for (int s = 0; s < kNormedMeanMaxStreams; ++s) {
        if (s < streams) {
            float sum = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = bf16_element(xs[s], i);
                sum += x * x;
            }
            for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset); }
            if (lane == 0) { partial[s][warp] = sum; }
        }
    }
    __syncthreads();
    if (threadIdx.x < streams) {
        float total = 0.0F;
        for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) { total += partial[threadIdx.x][w]; }
        inv[threadIdx.x] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    if (!active) { return; }
    float acc[8] = {};
#pragma unroll
    for (int s = 0; s < kNormedMeanMaxStreams; ++s) {
        if (s < streams) {
            float w[8];
            load8(weight + static_cast<std::size_t>(s) * hidden + static_cast<std::size_t>(v) * 8, w);
            const float r = inv[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[i] += bf16_element(xs[s], i) * r * (1.0F + w[i]); }
        }
    }
    uint4 packed;
    bf16* o = reinterpret_cast<bf16*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[i] = __float2bfloat16_rn(acc[i] / static_cast<float>(streams)); }
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(blockIdx.x) * hidden + static_cast<std::size_t>(v) * 8) = packed;
}

// The composed route's steps (private since hyper_connection_mix).
void hyper_connection_norm(const Tensor& residual, const Tensor& weight, std::int32_t streams,
                           float eps, Tensor& out, cudaStream_t stream) {
    require(streams > 0 && contiguous_2d(residual, DType::BF16) && contiguous_2d(out, DType::BF16) &&
                (contiguous_2d(weight, DType::BF16) || contiguous_2d(weight, DType::FP32)),
            "norm requires contiguous BF16 tensors and a BF16 or FP32 weight");
    const int width = residual.ne[0], columns = residual.ne[1];
    require(width % streams == 0 && (width / streams) % 8 == 0 && weight.ne[0] == width &&
                weight.ne[1] == 1 && out.ne[0] == width && out.ne[1] == columns && columns > 0,
            "norm shapes disagree");
    require(eps > 0, "norm epsilon must be positive");
    require(width / streams <= kThreads * kNormPerThread, "norm streams are wider than 4096");
    if (weight.dtype == DType::FP32) {
        norm_kernel<float><<<dim3(streams, grid_rows(columns)), kThreads, 0, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const float*>(weight.data), width / streams, width,
            columns, eps, static_cast<bf16*>(out.data));
    } else {
        norm_kernel<bf16><<<dim3(streams, grid_rows(columns)), kThreads, 0, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const bf16*>(weight.data), width / streams, width,
            columns, eps, static_cast<bf16*>(out.data));
    }
    check_launch("norm");
}

void hyper_connection_gates(const Tensor& z, std::int32_t rank, std::int32_t streams, Tensor& mix,
                            Tensor* inject, cudaStream_t stream) {
    require(contiguous_2d(z, DType::BF16) && contiguous_2d(mix, DType::BF16) && rank > 0 && streams > 0,
            "gates require contiguous BF16 tensors");
    const int columns = z.ne[1];
    const int rows    = rank + (inject != nullptr ? streams : 0);
    require(z.ne[0] == rows && mix.ne[0] == rank && mix.ne[1] == columns && columns > 0,
            "gates shapes disagree");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams &&
                    inject->ne[1] == columns,
                "gates inject output must be FP32 [S, T]");
    }
    gates_kernel<<<dim3((rows + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const bf16*>(z.data), rows, rank, streams, columns, static_cast<bf16*>(mix.data),
        inject != nullptr ? static_cast<float*>(inject->data) : nullptr);
    check_launch("gates");
}

void hyper_connection_gates_split(const Tensor& z_mix, const Tensor& z_inject, std::int32_t rank, std::int32_t streams,
                                  Tensor& mix, Tensor& inject, cudaStream_t stream) {
    require(contiguous_2d(z_mix, DType::BF16) && contiguous_2d(z_inject, DType::BF16) && contiguous_2d(mix, DType::BF16) &&
                contiguous_2d(inject, DType::FP32) && rank > 0 && streams > 0,
            "split gates require contiguous BF16 rows and an FP32 inject output");
    const int columns = z_mix.ne[1];
    require(z_mix.ne[0] == rank && z_inject.ne[0] == streams && z_inject.ne[1] == columns && mix.ne[0] == rank &&
                mix.ne[1] == columns && inject.ne[0] == streams && inject.ne[1] == columns && columns > 0,
            "split gates shapes disagree");
    gates_split_kernel<<<dim3((rank + streams + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const bf16*>(z_mix.data), static_cast<const bf16*>(z_inject.data), rank, streams, columns,
        static_cast<bf16*>(mix.data), static_cast<float*>(inject.data));
    check_launch("split gates");
}

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The composed route's intermediates: Rn, z, m and u in BF16, then the projections' own workspace.
// The composed route's buffers for calls of up to `max_tokens` columns: the normalized residual, z and m, and unless
// the up + collapse route keeps W_up m on chip (`up_collapse`), u and the up linear's scratch.
std::size_t composed_bytes(const Weight& down, const Weight& up, LinearPolicy policy, std::int32_t streams,
                           std::int32_t rank, std::int32_t max_tokens, bool up_collapse) {
    const auto width = static_cast<std::size_t>(up.n);
    const auto T     = static_cast<std::size_t>(max_tokens);
    (void)streams;
    // bf16_p12 matrices run their linears decoded (hyper_connection_mix).
    const auto format = [](const Weight& w) { return w.qtype == QType::BF16_P12 ? QType::BF16 : w.qtype; };
    const std::size_t down_scratch = linear_workspace_capacity_bytes(format(down), down.n, down.k, policy, 1, max_tokens);
    const std::size_t shared       = align256(width * T * 2) + align256(static_cast<std::size_t>(down.n) * T * 2) +
                               align256(static_cast<std::size_t>(rank) * T * 2);
    if (up_collapse) { return shared + down_scratch; }
    return shared + align256(width * T * 2) +
           std::max(down_scratch, linear_workspace_capacity_bytes(format(up), up.n, up.k, policy, 1, max_tokens));
}

} // namespace

namespace detail {

void hc_collapse(const Tensor& u, const Tensor& normalized, std::int32_t streams, Tensor& x, cudaStream_t stream) {
    require(contiguous_2d(u, DType::BF16) && contiguous_2d(normalized, DType::BF16) &&
                contiguous_2d(x, DType::BF16) && streams > 0,
            "collapse requires contiguous BF16 tensors");
    const int width = u.ne[0], columns = u.ne[1], hidden = x.ne[0];
    require(width == streams * hidden && normalized.ne[0] == width && normalized.ne[1] == columns &&
                x.ne[1] == columns && columns > 0,
            "collapse shapes disagree");
    collapse_kernel<<<dim3((hidden + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const bf16*>(u.data), static_cast<const bf16*>(normalized.data), hidden, streams, columns,
        static_cast<bf16*>(x.data));
    check_launch("collapse");
}

} // namespace detail

namespace {

// A bf16_p12 weight's BF16 matrix decoded into the workspace (its bits), or the weight itself.
Weight decoded_bf16(const Weight& w, WorkspaceArena& workspace, cudaStream_t stream) {
    if (w.qtype != QType::BF16_P12) { return w; }
    const DeviceSpan span = workspace.alloc_bytes(static_cast<std::size_t>(w.n) * static_cast<std::size_t>(w.k) * 2);
    detail::bf16_p12_unpack(w, span.data, stream);
    Weight out;
    out.payload       = span.data;
    out.payload_bytes = span.bytes;
    out.qtype         = QType::BF16;
    out.layout        = QuantLayout::Contiguous;
    out.ndim          = 2;
    out.n = out.shape[0] = out.padded_shape[0] = w.n;
    out.k = out.shape[1] = out.padded_shape[1] = w.k;
    out.qdata = span.data;
    return out;
}

// decoded_bf16's bytes for a weight.
std::size_t decoded_bytes(const Weight& w) {
    return w.qtype == QType::BF16_P12 ? align256(static_cast<std::size_t>(w.n) * static_cast<std::size_t>(w.k) * 2) : 0;
}

} // namespace

namespace {

// The composed route's last steps from the gates' m: W_up m and the collapse into x, or the up + collapse route that
// keeps u on chip where it serves the call.
void compose_up(const Tensor& m, const Weight& up_bf16, const Tensor& normalized, LinearPolicy policy,
                std::int32_t streams, Tensor& x, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t T = m.ne[1], hidden = x.ne[0];
    if (detail::hc_up_collapse_supported(up_bf16, hidden, streams, T)) {
        // Q8 W_up beyond the fused decode route: u stays in the MMA tile (bit-identical, §19.3.23).
        detail::hc_up_collapse(m, up_bf16, normalized, streams, x, stream);
        return;
    }
    Tensor u = workspace.alloc(DType::BF16, {up_bf16.n, T});
    linear(m, up_bf16, u, policy, workspace, stream);
    detail::hc_collapse(u, normalized, streams, x, stream);
}

} // namespace

bool hyper_connection_mix_takes_normalized(const Weight& down, const Weight* inject_rows, const Weight& up,
                                           LinearPolicy policy, std::int32_t streams, std::int32_t rank,
                                           std::int32_t columns) noexcept {
    return streams > 0 &&
           detail::hc_prefill_supported(down, inject_rows, up, up.n / streams, streams, rank, columns, policy);
}

namespace {

// The prefill route from the caller's normalized residual, or the mix's own norm of the residual.
void mix_prefill(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight* inject_rows,
                 const Weight& up, std::int32_t streams, std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                 const Tensor* normalized, WorkspaceArena& workspace, cudaStream_t stream) {
    if (normalized != nullptr) {
        require(contiguous_2d(*normalized, DType::BF16) && normalized->ne[0] == residual.ne[0] &&
                    normalized->ne[1] == residual.ne[1],
                "mix's normalized residual must be contiguous BF16 of the residual's shape");
        detail::hc_prefill(*normalized, down, inject_rows, up, streams, rank, x, inject, workspace, stream);
        return;
    }
    Tensor own = workspace.alloc(DType::BF16, {residual.ne[0], residual.ne[1]});
    hyper_connection_norm(residual, norm_weight, streams, eps, own, stream);
    detail::hc_prefill(own, down, inject_rows, up, streams, rank, x, inject, workspace, stream);
}

} // namespace

void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                          const Weight& up, LinearPolicy policy, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream, const Tensor* normalized) {
    require(contiguous_2d(residual, DType::BF16) && contiguous_2d(x, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)) && streams > 0 &&
                rank > 0,
            "mix requires contiguous BF16 tensors and a BF16 or FP32 norm weight");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && norm_weight.ne[0] == residual.ne[0] &&
                down.k == residual.ne[0] && up.n == residual.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "mix shapes disagree");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams && inject->ne[1] == T,
                "mix inject output must be FP32 [S, T]");
    }
    require(eps > 0, "mix epsilon must be positive");
    const bool prefill = hyper_connection_mix_takes_normalized(down, nullptr, up, policy, streams, rank, T);
    require(normalized == nullptr || prefill, "mix takes a normalized residual only on its prefill route");
    auto scope = workspace.scope();
    if (detail::hc_mix_fused_supported(down, up, hidden, streams, rank, T)) {
        const DeviceSpan partials = workspace.alloc_bytes(detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
        detail::hc_mix_fused(residual, norm_weight, down, up, streams, rank, eps, x, inject, partials.data, stream);
        return;
    }
    if (prefill) {
        mix_prefill(residual, norm_weight, down, nullptr, up, streams, rank, eps, x, inject, normalized, workspace,
                    stream);
        return;
    }
    detail::hc_mix_composed(residual, norm_weight, down, nullptr, up, policy, policy, streams, rank, eps, x, inject,
                            workspace, stream);
}

namespace detail {

void hc_mix_composed(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight* inject_rows,
                     const Weight& up, LinearPolicy policy, LinearPolicy inject_policy, std::int32_t streams,
                     std::int32_t rank, float eps, Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                     cudaStream_t stream) {
    const std::int32_t T = residual.ne[1];
    auto scope           = workspace.scope();
    // bf16_p12 weights past the fused route: decoded into the workspace (a mixer's matrices are a few MB), then the
    // BF16 steps, which give those BF16 weights' bits.
    const Weight down_bf16 = decoded_bf16(down, workspace, stream);
    const Weight up_bf16   = decoded_bf16(up, workspace, stream);
    Tensor normalized      = workspace.alloc(DType::BF16, {residual.ne[0], T});
    hyper_connection_norm(residual, norm_weight, streams, eps, normalized, stream);
    Tensor m = workspace.alloc(DType::BF16, {rank, T});
    if (inject_rows == nullptr) {
        Tensor z = workspace.alloc(DType::BF16, {down.n, T});
        linear(normalized, down_bf16, z, policy, workspace, stream);
        hyper_connection_gates(z, rank, streams, m, inject, stream);
    } else {
        const Weight inject_bf16 = decoded_bf16(*inject_rows, workspace, stream);
        Tensor z_mix             = workspace.alloc(DType::BF16, {rank, T});
        Tensor z_inject          = workspace.alloc(DType::BF16, {streams, T});
        linear(normalized, down_bf16, z_mix, policy, workspace, stream);
        linear(normalized, inject_bf16, z_inject, inject_policy, workspace, stream);
        hyper_connection_gates_split(z_mix, z_inject, rank, streams, m, *inject, stream);
    }
    compose_up(m, up_bf16, normalized, policy, streams, x, workspace, stream);
}

} // namespace detail

void hyper_connection_mix_split(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                const Weight& inject_rows, const Weight& up, LinearPolicy policy,
                                LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank, float eps,
                                Tensor& x, Tensor& inject, WorkspaceArena& workspace, cudaStream_t stream,
                                const Tensor* normalized) {
    require(contiguous_2d(residual, DType::BF16) && contiguous_2d(x, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)) && streams > 0 &&
                rank > 0,
            "split mix requires contiguous BF16 tensors and a BF16 or FP32 norm weight");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && norm_weight.ne[0] == residual.ne[0] &&
                down.k == residual.ne[0] && inject_rows.k == residual.ne[0] && up.n == residual.ne[0] &&
                up.k == rank && down.n == rank && inject_rows.n == streams,
            "split mix shapes disagree");
    require(contiguous_2d(inject, DType::FP32) && inject.ne[0] == streams && inject.ne[1] == T,
            "split mix inject output must be FP32 [S, T]");
    require(eps > 0, "split mix epsilon must be positive");
    const bool prefill = policy == inject_policy &&
                         hyper_connection_mix_takes_normalized(down, &inject_rows, up, policy, streams, rank, T);
    require(normalized == nullptr || prefill, "split mix takes a normalized residual only on its prefill route");
    (void)hidden;
    auto scope = workspace.scope();
    if (prefill) {
        mix_prefill(residual, norm_weight, down, &inject_rows, up, streams, rank, eps, x, &inject, normalized,
                    workspace, stream);
        return;
    }
    detail::hc_mix_composed(residual, norm_weight, down, &inject_rows, up, policy, inject_policy, streams, rank, eps, x,
                            &inject, workspace, stream);
}

bool hyper_connection_mix_a8_encoded(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                     const Weight& up, std::int32_t streams, std::int32_t rank, float eps, Tensor& x,
                                     Tensor* inject, Tensor& encoded, bool sums, WorkspaceArena& workspace,
                                     cudaStream_t stream) {
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    if (!contiguous_2d(residual, DType::BF16) || !contiguous_2d(x, DType::BF16) || x.ne[1] != T ||
        residual.ne[0] != streams * hidden || !detail::hc_mix_fused_supported(down, up, hidden, streams, rank, T) ||
        !detail::hc_mix_fused_a8_supported(norm_weight, T)) {
        return false;
    }
    require(encoded.dtype == DType::I32 && encoded.is_contiguous() && encoded.ne[1] == T && encoded.ne[2] == 1 &&
                encoded.ne[3] == 1 && encoded.ne[0] >= static_cast<std::int64_t>(hidden / 32 * (sums ? 10 : 9)),
            "mix's 8-bit copy must be contiguous I32 [the projection's column words, T]");
    require(down.n == rank + (inject != nullptr ? streams : 0) && eps > 0, "mix shapes disagree");
    auto scope                = workspace.scope();
    const DeviceSpan partials = workspace.alloc_bytes(detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
    detail::hc_mix_fused(residual, norm_weight, down, up, streams, rank, eps, x, inject, partials.data, stream,
                         {static_cast<std::int32_t*>(encoded.data), static_cast<std::int32_t>(encoded.ne[0]), sums});
    return true;
}

bool hyper_connection_bf16_p12_supported(std::int32_t n, std::int32_t k) noexcept {
    return n > 0 && k > 0 && k % 8 == 0 && k < 65536;
}

namespace {

// The composed route's workspace for every T in [1, max_tokens] (with `inject_rows`, the split route's: their z, their
// linear's scratch and their decoded copy besides).
std::size_t composed_capacity(const Weight& down, const Weight* inject_rows, const Weight& up, LinearPolicy policy,
                              LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank,
                              std::int32_t max_tokens) {
    // Calls of up to 96 columns compose W_up m as u; wider ones keep it on chip where the up + collapse route serves
    // them (hc_up_collapse_supported: a Q8 W_up past 96 columns, whatever the width beyond).
    constexpr std::int32_t kComposedUpColumns = 96;
    const std::int32_t narrow = std::min(max_tokens, kComposedUpColumns);
    std::size_t bytes         = composed_bytes(down, up, policy, streams, rank, narrow, false);
    if (max_tokens > kComposedUpColumns) {
        const bool collapse = detail::hc_up_collapse_supported(up, up.n / streams, streams, max_tokens);
        bytes = std::max(bytes, composed_bytes(down, up, policy, streams, rank, max_tokens, collapse));
    }
    bytes += decoded_bytes(down) + decoded_bytes(up);
    if (inject_rows != nullptr) {
        const auto format = [](const Weight& w) { return w.qtype == QType::BF16_P12 ? QType::BF16 : w.qtype; };
        bytes += align256(static_cast<std::size_t>(streams) * static_cast<std::size_t>(max_tokens) * 2) +
                 decoded_bytes(*inject_rows) +
                 linear_workspace_capacity_bytes(format(*inject_rows), inject_rows->n, inject_rows->k, inject_policy, 1,
                                                 max_tokens);
    }
    return bytes;
}

// hyper_connection_mix's (inject_rows null) or hyper_connection_mix_split's workspace for every T in [1, max_tokens]:
// the fused route's, the composed route's up to the prefill route's first width (every width without it), and the
// prefill route's beyond (without its own normalized residual where the caller gives it, `normalized`).
std::size_t mix_capacity(const Weight& down, const Weight* inject_rows, const Weight& up, LinearPolicy policy,
                         LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank, std::int32_t max_tokens,
                         bool normalized) {
    const bool prefill = (inject_rows == nullptr || policy == inject_policy) &&
                         hyper_connection_mix_takes_normalized(down, inject_rows, up, policy, streams, rank, max_tokens);
    const std::int32_t composed = prefill ? std::min(max_tokens, detail::kHcPrefillMinColumns) : max_tokens;
    std::size_t bytes = composed_capacity(down, inject_rows, up, policy, inject_policy, streams, rank, composed);
    if (prefill) {
        bytes = std::max(bytes, detail::hc_prefill_workspace_bytes(down, inject_rows, up, streams, rank, max_tokens,
                                                                   !normalized));
    }
    if (inject_rows == nullptr) {
        for (std::int32_t T = 1; T <= std::min(max_tokens, detail::kHcMixFusedMaxColumns); ++T) {
            bytes = std::max(bytes, detail::hc_mix_fused_workspace_bytes(down.n, streams, T) + 256);
        }
    }
    return bytes;
}

} // namespace

std::size_t hyper_connection_mix_workspace_capacity_bytes(const Weight& down, const Weight& up, LinearPolicy policy,
                                                          std::int32_t streams, std::int32_t rank,
                                                          std::int32_t max_tokens, bool normalized) {
    require(max_tokens > 0 && streams > 0 && rank > 0, "mix workspace needs positive T, streams and rank");
    return mix_capacity(down, nullptr, up, policy, policy, streams, rank, max_tokens, normalized);
}

std::size_t hyper_connection_mix_split_workspace_capacity_bytes(const Weight& down, const Weight& inject_rows,
                                                                const Weight& up, LinearPolicy policy,
                                                                LinearPolicy inject_policy, std::int32_t streams,
                                                                std::int32_t rank, std::int32_t max_tokens,
                                                                bool normalized) {
    require(max_tokens > 0 && streams > 0 && rank > 0, "split mix workspace needs positive T, streams and rank");
    // hyper_connection_mix's over down alone (a call without injects runs it), and the split route's.
    return std::max(mix_capacity(down, nullptr, up, policy, policy, streams, rank, max_tokens, normalized),
                    mix_capacity(down, &inject_rows, up, policy, inject_policy, streams, rank, max_tokens, normalized));
}

void hyper_connection_inject(const Tensor& y, const Tensor& inject, Tensor& residual,
                             cudaStream_t stream) {
    require(contiguous_2d(y, DType::BF16) && contiguous_2d(inject, DType::FP32) &&
                contiguous_2d(residual, DType::BF16),
            "inject requires contiguous tensors");
    const int hidden = y.ne[0], columns = y.ne[1], streams = inject.ne[0];
    require(inject.ne[1] == columns && residual.ne[0] == streams * hidden && residual.ne[1] == columns &&
                columns > 0,
            "inject shapes disagree");
    if (pdl::launch_consumer({dim3((hidden + kThreads - 1) / kThreads, grid_rows(columns)), dim3(kThreads), 0, stream},
                             inject_kernel, static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
                             hidden, streams, columns, static_cast<bf16*>(residual.data)) != cudaSuccess) {
        check_launch("inject");
    }
}

void hyper_connection_normalize(const Tensor& residual, const Tensor& norm_weight, std::int32_t streams, float eps,
                                Tensor& normalized, cudaStream_t stream) {
    hyper_connection_norm(residual, norm_weight, streams, eps, normalized, stream);
}

void hyper_connection_inject_norm(const Tensor& y, const Tensor& inject, Tensor& residual, const Tensor& norm_weight,
                                  float eps, Tensor& normalized, cudaStream_t stream) {
    require(contiguous_2d(y, DType::BF16) && contiguous_2d(inject, DType::FP32) && contiguous_2d(residual, DType::BF16) &&
                contiguous_2d(normalized, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)),
            "inject norm requires contiguous tensors and a BF16 or FP32 norm weight");
    const int hidden = y.ne[0], columns = y.ne[1], streams = inject.ne[0];
    require(inject.ne[1] == columns && residual.ne[0] == streams * hidden && residual.ne[1] == columns && columns > 0 &&
                normalized.ne[0] == residual.ne[0] && normalized.ne[1] == columns &&
                norm_weight.ne[0] == residual.ne[0] && norm_weight.ne[1] == 1,
            "inject norm shapes disagree");
    require(streams > 0 && streams <= kInjectNormMaxStreams && hidden % 8 == 0 && hidden <= kThreads * kNormPerThread &&
                eps > 0,
            "inject norm takes 1-4 streams of at most 4096 features (a multiple of 8) and eps > 0");
    const auto launch = [&]<class Norm, int PerThread>() {
        inject_norm_kernel<Norm, PerThread><<<columns, kThreads, 0, stream>>>(
            static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data),
            static_cast<const Norm*>(norm_weight.data), hidden, streams, eps, static_cast<bf16*>(residual.data),
            static_cast<bf16*>(normalized.data));
    };
    const bool narrow = hidden <= 8 * kThreads;
    if (norm_weight.dtype == DType::FP32) {
        narrow ? launch.template operator()<float, 8>() : launch.template operator()<float, kNormPerThread>();
    } else {
        narrow ? launch.template operator()<bf16, 8>() : launch.template operator()<bf16, kNormPerThread>();
    }
    check_launch("inject norm");
}

void hyper_connection_expand(const Tensor& x, std::int32_t streams, Tensor& residual,
                             cudaStream_t stream) {
    require(contiguous_2d(x, DType::BF16) && contiguous_2d(residual, DType::BF16) && streams > 0,
            "expand requires contiguous BF16 tensors");
    const int hidden = x.ne[0], columns = x.ne[1];
    require(residual.ne[0] == streams * hidden && residual.ne[1] == columns && columns > 0,
            "expand shapes disagree");
    expand_kernel<<<dim3((hidden + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const bf16*>(x.data), hidden, streams, columns, static_cast<bf16*>(residual.data));
    check_launch("expand");
}

void hyper_connection_stream_mean(const Tensor& residual, std::int32_t streams, Tensor& out,
                                  cudaStream_t stream) {
    require(contiguous_2d(residual, DType::BF16) && streams > 0 && out.data != nullptr &&
                out.dtype == DType::BF16 && out.ne[2] == 1 && out.ne[3] == 1 && out.nb[0] == 2 &&
                out.nb[1] % 2 == 0 && out.nb[1] >= 2LL * out.ne[0],
            "stream mean requires a contiguous BF16 residual and BF16 output columns");
    const int hidden = out.ne[0], columns = out.ne[1];
    require(residual.ne[0] == streams * hidden && residual.ne[1] == columns && columns > 0,
            "stream mean shapes disagree");
    stream_mean_kernel<<<dim3((hidden + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const bf16*>(residual.data), hidden, streams, columns, out.nb[1] / 2,
        static_cast<bf16*>(out.data));
    check_launch("stream mean");
}

void hyper_connection_normed_stream_mean(const Tensor& residual, const Tensor& norm_weight, std::int32_t streams,
                                         float eps, Tensor& out, cudaStream_t stream) {
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    require(streams > 0 && streams <= kNormedMeanMaxStreams && contiguous_2d(residual, DType::BF16) &&
                contiguous_2d(out, DType::BF16) &&
                (contiguous_2d(norm_weight, DType::BF16) || contiguous_2d(norm_weight, DType::FP32)),
            "normed stream mean requires contiguous BF16 tensors, a BF16 or FP32 norm weight and 1-8 streams");
    const int hidden = out.ne[0], columns = out.ne[1];
    require(residual.ne[0] == static_cast<std::int64_t>(streams) * hidden && residual.ne[1] == columns && columns > 0 &&
                norm_weight.ne[0] == residual.ne[0] && norm_weight.ne[1] == 1,
            "normed stream mean shapes disagree");
    require(hidden > 0 && hidden % 8 == 0 && hidden / 8 <= 1024 && eps > 0 && aligned(residual.data) &&
                aligned(norm_weight.data) && aligned(out.data),
            "normed stream mean needs 16-byte aligned operands, H a multiple of 8 up to 8192 and eps > 0");
    const int threads = (hidden / 8 + 31) / 32 * 32;
    if (norm_weight.dtype == DType::FP32) {
        normed_stream_mean_kernel<float><<<columns, threads, 0, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const float*>(norm_weight.data), hidden, streams, eps,
            static_cast<bf16*>(out.data));
    } else {
        normed_stream_mean_kernel<bf16><<<columns, threads, 0, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const bf16*>(norm_weight.data), hidden, streams, eps,
            static_cast<bf16*>(out.data));
    }
    check_launch("normed stream mean");
}

} // namespace infernix::ops
