#pragma once

// Tile helpers of the vector-quantized cache kernels. Every kernel stages one tile's persistent
// code rows and row scales in shared memory, expands them into the INT8-G64 tile layout of the
// INT8 kernels (K widened from the 4-bit levels and V from the 2-bit codebook, the row scale repeated
// as every group scale) and takes keys of the exact window from their INT8 window slots instead
// when the slot tag matches the staged codes.

#include "ops/kv_cache/append/vq2_kernel.cuh"
#include "ops/kv_cache/kv_window.cuh"
#include "ops/kv_cache/q4_lloyd_codec.cuh"
#include "ops/kv_cache/vq2_codec.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kVqKeyCodeBytes = kKVCacheQ4CodeBytes;
inline constexpr int kVqValueCodeBytes = kKVCacheVq2CodeBytes;

// Copies the 4 KiB INT8 codebook into shared memory (16-byte aligned).
__device__ __forceinline__ void vq_stage_codebook(std::int8_t* codebook, int thread, int threads) {
    const auto* source = reinterpret_cast<const int4*>(g_kv_cache_vq2_codebook);
    auto* destination  = reinterpret_cast<int4*>(codebook);
    for (int i = thread; i < kKVCacheVq2Patterns * 8 / 16; i += threads)
        destination[i] = source[i];
}

// Eight INT8 coordinates [8w, 8w + 8) of one staged key row.
__device__ __forceinline__ uint2 vq_decode_key_word(const std::uint8_t* row, int word) {
    return kv_cache_q4_decode_word(reinterpret_cast<const std::uint32_t*>(row)[word]);
}

__device__ __forceinline__ uint2 vq_decode_value_word(const std::uint8_t* row, int word,
                                                      const std::int8_t* codebook) {
    return kv_cache_vq2_decode_word(reinterpret_cast<const std::uint16_t*>(row)[word], codebook);
}

// The same value word with the sign masks read from a staged table (kv_cache_vq2_stage_sign_masks).
__device__ __forceinline__ uint2 vq_decode_value_word(const std::uint8_t* row, int word,
                                                      const std::int8_t* codebook,
                                                      const uint2* sign_masks) {
    return kv_cache_vq2_decode_word_lut(reinterpret_cast<const std::uint16_t*>(row)[word], codebook,
                                        sign_masks);
}

// The window tag a slot must carry to stand in for this staged row (kv_window.cuh).
template <int CodeBytes>
__device__ __forceinline__ std::uint32_t vq_row_tag(int position, const std::uint8_t* row,
                                                    __half scale) {
    std::uint32_t hash = kv_window_tag_begin(position);
#pragma unroll 8
    for (int i = 0; i < CodeBytes / 4; ++i)
        hash = kv_window_tag_step(hash, reinterpret_cast<const std::uint32_t*>(row)[i]);
    return kv_window_tag_finish(hash, static_cast<std::uint32_t>(__half_as_ushort(scale)));
}

} // namespace infernix::ops::detail
