#pragma once

#include <cuda_bf16.h>

#include <cfloat>
#include <cstdint>

namespace infernix::ops {

struct LayerNormMoments {
    float mean;
    float m2;
    int count;
};

__device__ __forceinline__ LayerNormMoments layer_norm_merge(LayerNormMoments a,
                                                             LayerNormMoments b) {
    if (b.count == 0) { return a; }
    if (a.count == 0) { return b; }
    const float delta = b.mean - a.mean;
    const int count   = a.count + b.count;
    const float ratio = static_cast<float>(b.count) / static_cast<float>(count);
    return LayerNormMoments{
        a.mean + delta * ratio,
        a.m2 + b.m2 +
            delta * delta *
                (static_cast<float>(a.count) * static_cast<float>(b.count) /
                 static_cast<float>(count)),
        count,
    };
}

__device__ __forceinline__ void layer_norm_update(LayerNormMoments& moments, float value) {
    ++moments.count;
    const float delta = value - moments.mean;
    moments.mean += delta / static_cast<float>(moments.count);
    moments.m2 += delta * (value - moments.mean);
}

// A row whose FP32 moments overflow although its values are finite (squared deviations past FLT_MAX: alternating
// +-1e19 at D 1024 or 1152, RX-112's boundary case, 2026-12-14) is normalized again from its values times a power of
// two s putting its largest magnitude in [1, 2): (s x - mean_s) / sqrt(m2_s / D + eps s^2) is the same quotient. The
// retry decision is the row's own (its moments), and a row with finite moments takes s = 1, its arithmetic and bits
// unchanged. The scale for a row's largest magnitude `peak`, or 1 when there is nothing to rescale.
__device__ __forceinline__ float layer_norm_rescale(float peak) {
    return peak > 0.0f && isfinite(peak) ? ldexpf(1.0f, -ilogbf(peak)) : 1.0f;
}

// A row of D 1024 or 1152 held in registers as BF16 pairs by one warp, Rows rows to a block (no shared memory, no
// barrier, no global scratch; candidates RX-112). The mean first, then the sum of squared deviations from the held
// pairs (explicit centering), then scale and bias from the same registers. A reduction is a butterfly over the lanes
// (every lane gets the same bits), so a row's result depends on the row alone. A row past the FP32 moment range takes
// the same scaled retry as the generic kernel below.
__device__ __forceinline__ float layer_norm_lane_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xffffffffu, value, offset); }
    return value;
}

__device__ __forceinline__ float layer_norm_lane_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <int D, int Rows>
__launch_bounds__(32 * Rows) __global__
    void layer_norm_packed_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight, const __nv_bfloat162* bias,
                                  __nv_bfloat162* out, std::int64_t rows, float eps) {
    constexpr int pairs = D / 2;
    constexpr int held  = pairs / 32;
    static_assert(held * 32 == pairs, "the row divides over the lanes");
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * Rows + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) { return; } // the row's one warp leaves whole
    const std::int64_t base = row * pairs;

    __nv_bfloat162 values[held], scales[held], shifts[held];
#pragma unroll
    for (int j = 0; j < held; ++j) {
        const int pair = j * 32 + lane;
        values[j]      = x[base + pair];
        scales[j]      = weight[pair];
        shifts[j]      = bias[pair];
    }

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < held; ++j) {
        const float2 v = __bfloat1622float2(values[j]);
        sum += v.x + v.y;
    }
    float mean    = layer_norm_lane_sum(sum) / static_cast<float>(D);
    float squares = 0.0f;
#pragma unroll
    for (int j = 0; j < held; ++j) {
        const float2 v = __bfloat1622float2(values[j]);
        const float a  = v.x - mean;
        const float b  = v.y - mean;
        squares        = fmaf(a, a, squares);
        squares        = fmaf(b, b, squares);
    }
    float m2    = layer_norm_lane_sum(squares);
    float scale = 1.0f;
    float inv;
    if (!(isfinite(mean) && isfinite(m2))) { // the row's own moments: its warp takes one branch
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < held; ++j) {
            const float2 v = __bfloat1622float2(values[j]);
            peak           = fmaxf(peak, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        scale = layer_norm_rescale(layer_norm_lane_max(peak));
        if (scale != 1.0f) {
            float again = 0.0f;
#pragma unroll
            for (int j = 0; j < held; ++j) {
                const float2 v = __bfloat1622float2(values[j]);
                again += v.x * scale + v.y * scale;
            }
            mean = layer_norm_lane_sum(again) / static_cast<float>(D);
            float again_squares = 0.0f;
#pragma unroll
            for (int j = 0; j < held; ++j) {
                const float2 v = __bfloat1622float2(values[j]);
                const float a  = v.x * scale - mean;
                const float b  = v.y * scale - mean;
                again_squares  = fmaf(a, a, again_squares);
                again_squares  = fmaf(b, b, again_squares);
            }
            m2 = layer_norm_lane_sum(again_squares);
            // eps s^2 can underflow beside a constant row's zero m2; its deviations are zero, so any finite inv gives bias.
            inv = rsqrtf(fmaxf(m2 / static_cast<float>(D) + eps * scale * scale, FLT_MIN));
        } else {
            inv = rsqrtf(m2 / static_cast<float>(D) + eps);
        }
    } else {
        inv = rsqrtf(m2 / static_cast<float>(D) + eps);
    }

#pragma unroll
    for (int j = 0; j < held; ++j) {
        const int pair = j * 32 + lane;
        const float2 v = __bfloat1622float2(values[j]);
        const float2 w = __bfloat1622float2(scales[j]);
        const float2 b = __bfloat1622float2(shifts[j]);
        out[base + pair] =
            __floats2bfloat162_rn((v.x * scale - mean) * inv * w.x + b.x, (v.y * scale - mean) * inv * w.y + b.y);
    }
}

template <int Block>
__global__ void layer_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                  const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t d,
                                  std::int64_t rows, float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t base = row * d;

    LayerNormMoments local{0.0f, 0.0f, 0};
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        const float value = __bfloat162float(x[base + i]);
        ++local.count;
        const float delta = value - local.mean;
        local.mean += delta / static_cast<float>(local.count);
        local.m2 += delta * (value - local.mean);
    }

    __shared__ float means[Block];
    __shared__ float m2s[Block];
    __shared__ int counts[Block];
    means[threadIdx.x]  = local.mean;
    m2s[threadIdx.x]    = local.m2;
    counts[threadIdx.x] = local.count;
    __syncthreads();

    for (int offset = Block / 2; offset > 0; offset >>= 1) {
        if (static_cast<int>(threadIdx.x) < offset) {
            const LayerNormMoments a{means[threadIdx.x], m2s[threadIdx.x], counts[threadIdx.x]};
            const LayerNormMoments b{means[threadIdx.x + offset], m2s[threadIdx.x + offset],
                                     counts[threadIdx.x + offset]};
            const LayerNormMoments merged = layer_norm_merge(a, b);
            means[threadIdx.x]            = merged.mean;
            m2s[threadIdx.x]              = merged.m2;
            counts[threadIdx.x]           = merged.count;
        }
        __syncthreads();
    }

    float mean  = means[0];
    float m2    = m2s[0];
    float scale = 1.0f;
    if (!(isfinite(mean) && isfinite(m2))) { // the row's own moments: the block takes one branch
        __syncthreads();                     // every thread has read means[0] and m2s[0]
        float peak = 0.0f;
        for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
            peak = fmaxf(peak, fabsf(__bfloat162float(x[base + i])));
        }
        means[threadIdx.x] = peak;
        __syncthreads();
        for (int offset = Block / 2; offset > 0; offset >>= 1) {
            if (static_cast<int>(threadIdx.x) < offset) {
                means[threadIdx.x] = fmaxf(means[threadIdx.x], means[threadIdx.x + offset]);
            }
            __syncthreads();
        }
        scale = layer_norm_rescale(means[0]);
        __syncthreads(); // every thread has read the peak
        if (scale != 1.0f) {
            LayerNormMoments again{0.0f, 0.0f, 0};
            for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
                layer_norm_update(again, __bfloat162float(x[base + i]) * scale);
            }
            means[threadIdx.x]  = again.mean;
            m2s[threadIdx.x]    = again.m2;
            counts[threadIdx.x] = again.count;
            __syncthreads();
            for (int offset = Block / 2; offset > 0; offset >>= 1) {
                if (static_cast<int>(threadIdx.x) < offset) {
                    const LayerNormMoments a{means[threadIdx.x], m2s[threadIdx.x], counts[threadIdx.x]};
                    const LayerNormMoments b{means[threadIdx.x + offset], m2s[threadIdx.x + offset],
                                             counts[threadIdx.x + offset]};
                    const LayerNormMoments merged = layer_norm_merge(a, b);
                    means[threadIdx.x]            = merged.mean;
                    m2s[threadIdx.x]              = merged.m2;
                    counts[threadIdx.x]           = merged.count;
                }
                __syncthreads();
            }
            mean = means[0];
            m2   = m2s[0];
        }
    }
    const float inv = rsqrtf(m2 / static_cast<float>(d) + eps * scale * scale);
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        const float value = (__bfloat162float(x[base + i]) * scale - mean) * inv;
        out[base + i] =
            __float2bfloat16_rn(value * __bfloat162float(weight[i]) + __bfloat162float(bias[i]));
    }
}

} // namespace infernix::ops
