#pragma once

// The device half of nvfp4_column_terms.h, for the kernels that write its planes: a CTA that holds a whole column encodes it
// with encode_nvfp4_column, one that holds a part of it under a scale known beforehand with store_nvfp4_column_quad.

#include "ops/common/memory.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"

#include <cstdint>

namespace infernix::ops::detail {

template <int K>
struct Nvfp4ColumnTermsRow {
    static constexpr int kGroupsPerRow = K / 16;
};

// 1 / p of a normal power of two, without a division's slow path.
__device__ __forceinline__ float inverse_power_of_two(float p) { return __uint_as_float((254U << 23) - __float_as_uint(p)); }

template <int K, Nvfp4ScaleLayout Layout>
__device__ __forceinline__ void store_nvfp4_column_group(const Nvfp4ColumnTerms& to, int term, int token, int group, uint2 code,
                                                         std::uint8_t scale) {
    std::int64_t code_at = static_cast<std::int64_t>(token) * (K / 2) + group * 8, scale_at = static_cast<std::int64_t>(token) * (K / 16) + group;
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        code_at  = nvfp4_tiled_code_offset<Layout>(token, group, K / 2);
        scale_at = nvfp4_tiled_scale_offset<Nvfp4ColumnTermsRow<K>, Layout>(token, group);
    }
    store_vec(to.codes + term * to.code_plane + code_at, code);
    to.scales[term * to.scale_plane + scale_at] = scale;
}

// A column, by the CTA's 256 threads: load(group, words) gives a group's 16 BF16 values, two a word, and store(term, group, code,
// scale) takes its encoding. `fixed` as encode_nvfp4_column_terms has it. Returns 1 / p; `top` takes the largest magnitude's BF16
// bits where the column's own scale is taken.
template <int K, int Terms, bool Reciprocal = false, class Load, class Store>
__device__ __forceinline__ float encode_nvfp4_column_with(float fixed, const Load& load, const Store& store, std::uint32_t& top) {
    constexpr int kGroups = K / 16, kMine = (kGroups + 255) / 256;
    __shared__ std::uint32_t tops[8];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    std::uint32_t words[kMine][8] = {};
    top = 0; // BF16 magnitudes order as integers
#pragma unroll
    for (int g = 0; g < kMine; ++g) {
        const int group = tid + g * 256;
        if (group >= kGroups) { continue; }
        load(group, words[g]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { top = max(top, max(words[g][i] & 0x7FFFU, words[g][i] >> 16 & 0x7FFFU)); }
    }
    float scale = fixed, inverse = inverse_power_of_two(fixed);
    if (fixed == 0.F) {
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) { top = max(top, __shfl_xor_sync(0xFFFFFFFFU, top, stride)); }
        if (lane == 0) { tops[tid >> 5] = top; }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 8; ++w) { top = max(top, tops[w]); }
        // p = 2^(10 - e) for a largest magnitude in [2^e, 2^(e + 1)); the clamp keeps p and 1 / p normal.
        const std::uint32_t exponent = min(max(top >> 7, 11U), 254U);
        scale                        = __uint_as_float((264U - exponent) << 23);
        inverse                      = __uint_as_float((exponent - 10U) << 23);
    }
    const auto encode = [&](const auto& some, int first) { // a thread's groups past the column's end are zero and not stored
        constexpr int kSome = sizeof(some) / sizeof(some[0]);
        Nvfp4QuantizedK16 terms[kSome][Terms];
        quantize_nvfp4_terms_groups<Terms, Reciprocal>(some, scale, terms);
#pragma unroll
        for (int g = 0; g < kSome; ++g) {
            const int group = tid + (first + g) * 256;
            if (group >= kGroups) { continue; }
#pragma unroll
            for (int term = 0; term < Terms; ++term) { store(term, group, make_uint2(terms[g][term].codes_lo, terms[g][term].codes_hi), terms[g][term].scale); }
        }
    };
#pragma unroll
    for (int g = 0; g + 1 < kMine; g += 2) { encode(reinterpret_cast<const std::uint32_t(&)[2][8]>(words[g]), g); }
    if constexpr (kMine % 2 != 0) { encode(reinterpret_cast<const std::uint32_t(&)[1][8]>(words[kMine - 1]), kMine - 1); }
    return inverse;
}

// Column `token` into the planes of nvfp4_column_terms.h.
template <int K, int Terms, Nvfp4ScaleLayout Layout, bool Reciprocal = false, class Load>
__device__ __forceinline__ void encode_nvfp4_column(const Nvfp4ColumnTerms& to, int token, float fixed, const Load& load) {
    std::uint32_t top;
    const float inverse = encode_nvfp4_column_with<K, Terms, Reciprocal>(
        fixed, load,
        [&](int term, int group, uint2 code, std::uint8_t scale) { store_nvfp4_column_group<K, Layout>(to, term, token, group, code, scale); }, top);
    if (threadIdx.x == 0) { to.inverse[token] = inverse; }
}

// Values [at, at + 4) of column `token` under the scale p, by lane at / 4 % 4 of four neighbours that hold the group. The bits of
// encode_nvfp4_column's `fixed` form; to.inverse is the caller's.
template <int K, int Terms>
__device__ __forceinline__ void store_nvfp4_column_quad(const Nvfp4ColumnTerms& to, bool tiled, int token, int at, uint2 values, float p) {
    constexpr auto kTiled = kNvfp4ColumnTermsTiled;
    const unsigned lane = threadIdx.x & 31U;
    const int group     = at / 16;
    const uint2 packed[1] = {values};
    std::uint16_t codes[1][Terms];
    std::uint8_t scales[1][Terms];
    quantize_nvfp4_terms_quads<Terms, false>(packed, p, 0xFU << (lane & ~3U), codes, scales);
    const std::int64_t code_at  = tiled ? nvfp4_tiled_code_offset<kTiled>(token, group, K / 2) : static_cast<std::int64_t>(token) * (K / 2) + group * 8;
    const std::int64_t scale_at = tiled ? nvfp4_tiled_scale_offset<Nvfp4ColumnTermsRow<K>, kTiled>(token, group) : static_cast<std::int64_t>(token) * (K / 16) + group;
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        *reinterpret_cast<std::uint16_t*>(to.codes + term * to.code_plane + code_at + at % 16 / 2) = codes[0][term];
        if (at % 16 == 0) { to.scales[term * to.scale_plane + scale_at] = scales[0][term]; }
    }
}

} // namespace infernix::ops::detail
