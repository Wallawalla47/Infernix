#pragma once
// The drafter's layers as the materializer's kernels read them, and a key head's norm, rotation and store.
#include "infernix/ops/context_kv_materialize.h"
#include "ops/common/rope_angle.cuh"
#include "ops/common/warp.cuh"
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace infernix::ops::detail {
namespace {
constexpr int kHeadDim = 128;

__device__ __forceinline__ int context_column(int column, int width, int prefix) {
    return width == prefix ? column : column / prefix * width + column % prefix;
}

struct DeviceLayerView {
    const std::uint8_t* key_codes;
    const std::uint8_t* key_scales;
    const std::uint8_t* value_codes;
    const std::uint8_t* value_scales;
    const __nv_bfloat16* key_norm;
    __nv_bfloat16* cache_k;
    __half* cache_v;
    std::int32_t padded_capacity;
    std::int32_t capacity_mask; // ring capacity - 1 (a power of two)
    bool rotate;                // false: a layer without RoPE
};

struct DeviceLayers {
    DeviceLayerView layer[kContextKVMaterializeMaxLayers];
    int count;    // the drafter's layers: the grid's layer extent (K and V per layer)
    int kv_heads; // K/V heads of 128 (8, or Qwen4-35B-A3B's 2): kv_heads * 128 projection rows
    // The rotation's inverse frequencies theta^(-2j/128), j < 64.
    double inv_frequency[64];
    float epsilon; // the key norm's
};

// dflash_rope_sincos's range reduction (rope_angle.cuh) over the call's frequencies.
__device__ __forceinline__ void rope_sincos(const DeviceLayers& layers, const int* positions,
                                            int token, int pair, float* sine, float* cosine) {
    reduced_sincos(static_cast<double>(positions[token]) * layers.inv_frequency[pair], sine, cosine);
}

// One key head, a warp: the lane's pair 2 * lane of the first (`low`) and the second half (`high`).
__device__ __forceinline__ void store_key_pair(float2 low, float2 high, const DeviceLayers& layers,
                                               DeviceLayerView layer, const int* positions,
                                               const int* slots, int column, int width, int head) {
    const int lane = threadIdx.x & 31;
    const int j    = lane * 2;
    float x0 = low.x, x1 = low.y, y0 = high.x, y1 = high.y;
    float sum           = warp_reduce_sum(x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1);
    const float inverse = rsqrtf(__shfl_sync(0xffffffffU, sum, 0) / 128.0f + layers.epsilon);
    x0 *= inverse * __bfloat162float(layer.key_norm[j]);
    x1 *= inverse * __bfloat162float(layer.key_norm[j + 1]);
    y0 *= inverse * __bfloat162float(layer.key_norm[j + 64]);
    y1 *= inverse * __bfloat162float(layer.key_norm[j + 65]);
    float sin0 = 0.0f, cos0 = 1.0f, sin1 = 0.0f, cos1 = 1.0f;
    if (layer.rotate) {
        rope_sincos(layers, positions, column, j, &sin0, &cos0);
        rope_sincos(layers, positions, column, j + 1, &sin1, &cos1);
    }
    const auto dst = 128LL * ((positions[column] & layer.capacity_mask) + (long long)layer.padded_capacity *
                                                               (head + layers.kv_heads * slots[column / width]));
    auto* out      = reinterpret_cast<__nv_bfloat162*>(layer.cache_k + dst);
    out[lane]      = __floats2bfloat162_rn(x0 * cos0 - y0 * sin0, x1 * cos1 - y1 * sin1);
    out[lane + 32] = __floats2bfloat162_rn(y0 * cos0 + x0 * sin0, y1 * cos1 + x1 * sin1);
}

__device__ __forceinline__ void store_key_head(const float* input, const DeviceLayers& layers,
                                               DeviceLayerView layer, const int* positions,
                                               const int* slots, int column, int width, int head) {
    const int j = (threadIdx.x & 31) * 2;
    store_key_pair({input[j], input[j + 1]}, {input[j + 64], input[j + 65]}, layers, layer, positions, slots, column,
                   width, head);
}

DeviceLayers make_device_layers(std::span<const ContextKVMaterializeLayerView> layers,
                                const std::array<double, 64>& inv_frequency, float epsilon) {
    if (layers.empty() || layers.size() > kContextKVMaterializeMaxLayers) {
        throw std::invalid_argument("context_kv_materialize: invalid layer count");
    }
    DeviceLayers result{};
    result.epsilon  = epsilon;
    result.count    = static_cast<int>(layers.size());
    result.kv_heads = static_cast<int>(layers.front().cache.num_kv_heads);
    for (int pair = 0; pair < 64; ++pair) { result.inv_frequency[pair] = inv_frequency[pair]; }
    for (int index = 0; index < result.count; ++index) {
        const ContextKVMaterializeLayerView& source = layers[static_cast<std::size_t>(index)];
        result.layer[index]                         = {
            static_cast<const std::uint8_t*>(source.key_weight.qdata),
            static_cast<const std::uint8_t*>(source.key_weight.scales),
            static_cast<const std::uint8_t*>(source.value_weight.qdata),
            static_cast<const std::uint8_t*>(source.value_weight.scales),
            static_cast<const __nv_bfloat16*>(source.key_norm_weight.data),
            static_cast<__nv_bfloat16*>(source.cache.k.data),
            static_cast<__half*>(source.cache.v.data),
            static_cast<std::int32_t>(source.cache.padded_capacity),
            static_cast<std::int32_t>(source.cache.capacity) - 1,
            source.rotate,
        };
    }
    return result;
}

} // namespace
} // namespace infernix::ops::detail
