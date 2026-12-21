// Inkling 2's NVFP4 row decoder, which Muse Glimmer's attention uses too (kv_codec.cuh includes it; it depends on no
// device symbol, so code without relocatable device code can test it).
#pragma once

#include "ops/kv_cache/nvfp4_group16_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::inkling2::detail {

// A row's 16-value group (its 8 code bytes, its E4M3 scale) as 16 represented words, the low half of each the earlier
// value: a key's BF16 words (Value false) or a value's FP16 words of code times scale. An E2M1 code times a finite E4M3
// scale has at most six significant bits and lies within both formats' normal range (or is zero, its sign kept), so the
// packed products are exact. The encoder writes no NaN scale (0x7F, 0xFF); a word of one is some NaN here.
template <bool Value>
__device__ __forceinline__ void kv_decode16_nvfp4(const std::uint8_t* codes, std::uint8_t scale, uint4& lo, uint4& hi) {
    if constexpr (Value) {
        const auto words = ::infernix::ops::kv_cache_nvfp4_dequant_f16x16(codes, scale);
        lo = make_uint4(words.lo.x, words.lo.y, words.lo.z, words.lo.w);
        hi = make_uint4(words.hi.x, words.hi.y, words.hi.z, words.hi.w);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(codes);
        const auto pair = [&](std::uint32_t word, int byte) {
            return ::infernix::ops::detail::nvfp4_scaled_pair_bf16(static_cast<std::uint8_t>(word >> (8 * byte)), scale);
        };
        lo = make_uint4(pair(raw.x, 0), pair(raw.x, 1), pair(raw.x, 2), pair(raw.x, 3));
        hi = make_uint4(pair(raw.y, 0), pair(raw.y, 1), pair(raw.y, 2), pair(raw.y, 3));
    }
}

} // namespace infernix::ops::inkling2::detail
