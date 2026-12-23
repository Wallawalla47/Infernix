#pragma once

// infernix::ops - RMSNorm kernels over contiguous BF16 rows.

#include "ops/common/math.cuh"
#include "core/pdl.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

enum class RmsEpilogue {
    Offset,
    Plain,
    RoundBeforeWeight, // BF16(x * inv) * weight
    Gated,        // x * inv * weight * SiLU(z)
    SigmoidGated, // x * inv * weight * sigmoid(z)
};

[[nodiscard]] __host__ __device__ constexpr bool rms_gated(RmsEpilogue epilogue) {
    return epilogue == RmsEpilogue::Gated || epilogue == RmsEpilogue::SigmoidGated;
}

template <RmsEpilogue Epilogue>
__device__ __forceinline__ float rmsnorm_epilogue(float x, float inv, float weight, float z) {
    if constexpr (Epilogue == RmsEpilogue::Offset) { weight += 1.0f; }
    if constexpr (Epilogue == RmsEpilogue::RoundBeforeWeight) {
        return __bfloat162float(__float2bfloat16_rn(x * inv)) * weight;
    }
    float value = x * inv * weight;
    if constexpr (Epilogue == RmsEpilogue::Gated) { value *= silu(z); }
    if constexpr (Epilogue == RmsEpilogue::SigmoidGated) { value *= 1.0f / (1.0f + expf(-z)); }
    return value;
}

// Fast geometry for D in {64, 128, 192, 256}. One warp owns one row, keeps the input in
// registers, and uses only warp shuffles for the reduction. Block is a scheduling choice rather
// than part of the row geometry.
template <RmsEpilogue Epilogue, int Block, bool Prefetch, int FixedD = 0>
__launch_bounds__(Block) __global__
    void rmsnorm_warp_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                    const __nv_bfloat162* z, __nv_bfloat162* out,
                                    std::int32_t input_d, std::int64_t rows, float eps) {
    pdl::enter();
    const int d = FixedD ? FixedD : input_d;
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock   = Block / kWarpSize;
    constexpr int kMaxPairsPerLane = 4;
    const int lane                 = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp                 = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row         = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[kMaxPairsPerLane];
    __nv_bfloat162 weights[kMaxPairsPerLane];
    __nv_bfloat162 gates[kMaxPairsPerLane];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            values[k] = x[row_base + pair];
            if constexpr (Prefetch) {
                weights[k] = weight[pair];
                if constexpr (rms_gated(Epilogue)) { gates[k] = z[row_base + pair]; }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_gated(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_gated(Epilogue)) { z_pair = z[row_base + pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_gated(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

// Implements: include/infernix/ops/gated_rmsnorm.h gated_rmsnorm_gate_first (Mistral 5's GDP output norm), D = 64.
// One warp owns a row and a lane one pair. The gated values u = x * SiLU(z) stay FP32 from the product to the output
// (the reference's one rounding); row r takes weight row r mod weight_rows (a head's own 64 weights).
template <int Block>
__launch_bounds__(Block) __global__
    void rmsnorm_gate_first_d64_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                       const __nv_bfloat162* z, __nv_bfloat162* out, std::int64_t rows,
                                       std::int32_t weight_rows, float eps) {
    pdl::enter();
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock = Block / kWarpSize;
    constexpr int kPairsPerRow   = 32;
    const int lane               = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp               = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const std::int64_t pair = row * kPairsPerRow + lane;
    const float2 xf         = __bfloat1622float2(x[pair]);
    const float2 zf         = __bfloat1622float2(z[pair]);
    const float2 wf         = __bfloat1622float2(weight[(row % weight_rows) * kPairsPerRow + lane]);
    const float u0          = xf.x * silu(zf.x);
    const float u1          = xf.y * silu(zf.y);
    float sum               = warp_reduce_sum(u0 * u0 + u1 * u1);
    float inv               = lane == 0 ? rsqrtf(sum * (1.0f / 64.0f) + eps) : 0.0f;
    inv                     = __shfl_sync(kFullWarpMask, inv, 0);
    out[pair]               = __floats2bfloat162_rn(u0 * inv * wf.x, u1 * inv * wf.y);
}

// Implements: include/infernix/ops/rmsnorm.h
// Match: aligned contiguous BF16, plain epilogue, D=128, sm_120a.
// Algorithm assumptions: exactly two BF16x2 values per lane; one warp owns one logical row.
template <RmsEpilogue Epilogue, int Block>
__launch_bounds__(Block) __global__
    void rmsnorm_d128_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                    const __nv_bfloat162* z, __nv_bfloat162* out, std::int64_t rows,
                                    float eps) {
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock = Block / kWarpSize;
    constexpr int kPairsPerRow   = 64;
    const int lane               = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp               = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = lane;
    const int pair1             = lane + kWarpSize;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    float sum                   = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum                         = warp_reduce_sum(sum);
    float inv                   = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    inv                         = __shfl_sync(kFullWarpMask, inv, 0);

    const float2 w0 = __bfloat1622float2(weight[pair0]);
    const float2 w1 = __bfloat1622float2(weight[pair1]);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (rms_gated(Epilogue)) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// Fast geometry for wide rows. One CTA owns one row and keeps up to MaxPairsPerThread BF16x2
// values per lane. The launcher admits only widths evenly divisible by the CTA vector span.
template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread, bool Prefetch, int FixedD = 0>
__launch_bounds__(Block) __global__
    void rmsnorm_cta_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                   const __nv_bfloat162* z, __nv_bfloat162* out,
                                   std::int32_t input_d, std::int64_t rows, float eps) {
    pdl::enter();
    const int d = FixedD ? FixedD : input_d;
    static_assert(Block % kWarpSize == 0);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const int pairs_per_thread  = pairs / Block;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    // Neither the weight nor the gate depends on the sum of squares, so under Prefetch both
    // are issued in the same pass as x and the two trips to memory overlap instead of running
    // back to back across the reduction. They cost registers, so the launcher turns this off
    // once the grid is wide enough that occupancy is worth more than the overlap.
    __nv_bfloat162 weights[MaxPairsPerThread];
    __nv_bfloat162 gates[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        if (k < pairs_per_thread) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            values[k]      = x[row_base + pair];
            if constexpr (Prefetch) {
                weights[k] = weight[pair];
                if constexpr (rms_gated(Epilogue)) { gates[k] = z[row_base + pair]; }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        if (k < pairs_per_thread) {
            const int pair  = static_cast<int>(threadIdx.x) + k * Block;
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_gated(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_gated(Epilogue)) { z_pair = z[row_base + pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_gated(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

// Implements: include/infernix/ops/rmsnorm.h
// Match: aligned contiguous BF16, ungated epilogue, D=2048, sm_120a.
// Algorithm assumptions: exactly two BF16x2 values per thread; one 512-thread CTA owns one row.
template <RmsEpilogue Epilogue>
__launch_bounds__(512) __global__
    void rmsnorm_d2048_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                     const __nv_bfloat162* z, __nv_bfloat162* out,
                                     std::int64_t rows, float eps) {
    constexpr int kBlock       = 512;
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;

    __shared__ float warp_sums[kBlock / kWarpSize];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum<kBlock>(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    const float2 w0 = __bfloat1622float2(weight[pair0]);
    const float2 w1 = __bfloat1622float2(weight[pair1]);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (rms_gated(Epilogue)) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// Rows the preloading instance of the generic kernel serves: wider than every fast route, at most
// kRmsPreloadMaxD (the Qwen4 MTP hidden_norm, d = 10240).
inline constexpr std::int32_t kRmsPreloadMinD = 8192;
inline constexpr std::int32_t kRmsPreloadMaxD = 16384;

// A 256-thread CTA's sum by a fixed tree, returned to every thread: threads 128 apart first, then 64, 32, 16, 8, 4, 2
// and 1. The first three levels join one lane's values over the eight warps, which each lane reads after the one
// barrier; the other five are a warp's shuffles (a + b is b + a, so every lane ends on lane 0's bits).
// Every thread of the CTA calls it with the kernel's 256-float scratch, which no later call may reuse.
__device__ __forceinline__ float rmsnorm_tree_sum(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    const float* of = scratch + (threadIdx.x & 31U); // this lane's value of warp w at of[32 w]
    float sum = ((of[0] + of[128]) + (of[64] + of[192])) + ((of[32] + of[160]) + (of[96] + of[224]));
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) { sum += __shfl_xor_sync(0xffffffffU, sum, offset); }
    return sum;
}

// The generic kernel's reduction: the 256 per-thread sums by the fixed tree, then the inverse RMS.
__device__ __forceinline__ float rmsnorm_generic_inv(float sum, float* scratch, std::int32_t d, float eps) {
    return rsqrtf(rmsnorm_tree_sum(sum, scratch) / static_cast<float>(d) + eps);
}

// Functional fallback outside the aligned fast domains. It intentionally favors a simple complete
// implementation over another family of shape-specific paths. Thread i owns elements i, i + 256,
// ... and sums their squares in that order; the shared tree is fixed.
//
// Preload > 0 is the instance for kRmsPreloadMinD < d <= Preload * 256 (ungated epilogues only):
// a thread issues every load of its at most Preload elements of x and of the weight before its
// first sum, so a row costs one memory round trip instead of a chain of dependent ones. The
// arithmetic and its order are the same, so both instances return the same bits.
template <RmsEpilogue Epilogue, int Preload = 0>
__launch_bounds__(256) __global__
    void rmsnorm_generic_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                                std::int64_t rows, float eps) {
    static_assert(Preload >= 0 && (Preload == 0 || !rms_gated(Epilogue)),
                  "the preloading instance serves the ungated epilogues");
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    __shared__ float scratch[256];
    if constexpr (Preload > 0) {
        __nv_bfloat16 xs[Preload];
        __nv_bfloat16 ws[Preload];
#pragma unroll
        for (int j = 0; j < Preload; ++j) {
            const std::int64_t i = threadIdx.x + static_cast<std::int64_t>(j) * blockDim.x;
            if (i < static_cast<std::int64_t>(d)) {
                xs[j] = x[base + i];
                ws[j] = weight[i];
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < Preload; ++j) {
            if (threadIdx.x + static_cast<std::int64_t>(j) * blockDim.x < static_cast<std::int64_t>(d)) {
                const float xv = __bfloat162float(xs[j]);
                sum += xv * xv;
            }
        }
        const float inv = rmsnorm_generic_inv(sum, scratch, d, eps);
#pragma unroll
        for (int j = 0; j < Preload; ++j) {
            const std::int64_t i = threadIdx.x + static_cast<std::int64_t>(j) * blockDim.x;
            if (i < static_cast<std::int64_t>(d)) {
                out[base + i] = __float2bfloat16_rn(rmsnorm_epilogue<Epilogue>(
                    __bfloat162float(xs[j]), inv, __bfloat162float(ws[j]), 0.0f));
            }
        }
    } else {
        float sum = 0.0f;
        for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
            const float xv = __bfloat162float(x[base + i]);
            sum += xv * xv;
        }
        const float inv = rmsnorm_generic_inv(sum, scratch, d, eps);
        for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
            const std::int64_t index = base + i;
            const float xv           = __bfloat162float(x[index]);
            const float wv           = __bfloat162float(weight[i]);
            float zv                 = 0.0f;
            if constexpr (rms_gated(Epilogue)) { zv = __bfloat162float(z[index]); }
            out[index] = __float2bfloat16_rn(rmsnorm_epilogue<Epilogue>(xv, inv, wv, zv));
        }
    }
}

} // namespace infernix::ops
