#pragma once

// LinearPolicy::AllowA4Residual on matrices whose release quantizes the weights only (Muse Glimmer 1.5's attention
// projections, its DFlash2 drafter's MLP): the activations as a sum of NVFP4 terms on the 4-bit tensor cores, at every width.
//
// A column x is scaled by the power of two p that puts its largest magnitude in [2^10, 2^11), exactly, and each group of
// 16 values is encoded as quantize_nvfp4_terms_k16 does: term 0 the NVFP4 encoding, each later term the encoding of what
// the earlier ones left. p makes the group scales fit E4M3 whatever the column's magnitude; the output is divided by it.
// The terms of a K64 step go into one FP32 chain over K, so a column's bits depend on neither the call's width nor its
// other columns.

#include "core/arena.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <bit>
#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kNvfp4ColumnTerms = 2;
// The planes of the tensor-map route (nvfp4_column_terms_tma.cu): whole tiles of 128 tokens, the padding zero.
inline constexpr auto kNvfp4ColumnTermsTiled = Nvfp4ScaleLayout::Tiled128;

struct Nvfp4ColumnTerms {
    std::uint8_t* codes      = nullptr; // [terms][tokens][K / 2], the tokens padded to whole tiles
    std::uint8_t* scales     = nullptr; // [terms][tokens][K / 16]
    float* inverse           = nullptr; // [tokens]: 1 / p
    std::int64_t code_plane  = 0;
    std::int64_t scale_plane = 0;
};

template <class Arena>
Nvfp4ColumnTerms allocate_nvfp4_column_terms(Arena& arena, std::int32_t tokens, std::int32_t k, int terms) {
    tokens = nvfp4_a4_padded_tokens(tokens, kNvfp4ColumnTermsTiled);
    const auto plane = [&](std::int32_t row_bytes) {
        return nvfp4_a4_checked_bytes(tokens, static_cast<std::size_t>(row_bytes));
    };
    const std::size_t codes = plane(k / 2), scales = plane(k / 16);
    const DeviceSpan c = arena.alloc_bytes(codes * terms, 256), s = arena.alloc_bytes(scales * terms, 256),
                     i = arena.alloc_bytes(plane(4), 256);
    return {static_cast<std::uint8_t*>(c.data), static_cast<std::uint8_t*>(s.data), static_cast<float*>(i.data),
            static_cast<std::int64_t>(codes), static_cast<std::int64_t>(scales)};
}

template <int K>
struct Nvfp4ColumnTermsRow {
    static constexpr int kGroupsPerRow = K / 16;
};

// One CTA a column; those past `tokens` zero a tiled layout's padding.
template <int K, int Terms, Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(256, 2) void nvfp4_column_terms_kernel(const __nv_bfloat16* __restrict__ input,
                                                                    std::uint8_t* __restrict__ codes,
                                                                    std::uint8_t* __restrict__ scales,
                                                                    float* __restrict__ inverse, std::int64_t code_plane,
                                                                    std::int64_t scale_plane, int tokens) {
    constexpr int kGroups = K / 16, kMine = (kGroups + 255) / 256;
    __shared__ std::uint32_t tops[8];
    pdl::enter();
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, token = static_cast<int>(blockIdx.x);
    const auto store = [&](int term, int group, uint2 code, std::uint8_t scale) {
        std::int64_t code_at = static_cast<std::int64_t>(token) * (K / 2) + group * 8, scale_at = static_cast<std::int64_t>(token) * kGroups + group;
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            code_at  = nvfp4_tiled_code_offset<Layout>(token, group, K / 2);
            scale_at = nvfp4_tiled_scale_offset<Nvfp4ColumnTermsRow<K>, Layout>(token, group);
        }
        store_vec(codes + term * code_plane + code_at, code);
        scales[term * scale_plane + scale_at] = scale;
    };
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        if (token >= tokens) {
            for (int group = tid; group < kGroups; group += 256) {
#pragma unroll
                for (int term = 0; term < Terms; ++term) { store(term, group, make_uint2(0U, 0U), 0); }
            }
            return;
        }
    }
    const auto* row = input + static_cast<std::int64_t>(token) * K;
    std::uint32_t words[kMine][8] = {};
    std::uint32_t top = 0; // the largest magnitude's BF16 bits, which order as integers
#pragma unroll
    for (int g = 0; g < kMine; ++g) {
        const int group = tid + g * 256;
        if (group >= kGroups) { continue; }
        const uint4 low = load_vec<uint4>(row + group * 16), high = load_vec<uint4>(row + group * 16 + 8);
        const std::uint32_t loaded[8] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            words[g][i] = loaded[i];
            top         = max(top, max(loaded[i] & 0x7FFFU, loaded[i] >> 16 & 0x7FFFU));
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) { top = max(top, __shfl_xor_sync(0xFFFFFFFFU, top, stride)); }
    if (lane == 0) { tops[tid >> 5] = top; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) { top = max(top, tops[w]); }
    // p = 2^(10 - e) for a largest magnitude in [2^e, 2^(e + 1)); the clamp keeps p and 1 / p normal.
    const std::uint32_t exponent = min(max(top >> 7, 11U), 254U);
    const float scale            = __uint_as_float((264U - exponent) << 23);
    if (tid == 0) { inverse[token] = __uint_as_float((exponent - 10U) << 23); }
#pragma unroll
    for (int g = 0; g < kMine; ++g) {
        const int group = tid + g * 256;
        if (group >= kGroups) { continue; }
        Nvfp4QuantizedK16 terms[Terms];
        quantize_nvfp4_terms_words(words[g], scale, terms);
#pragma unroll
        for (int term = 0; term < Terms; ++term) {
            store(term, group, make_uint2(terms[term].codes_lo, terms[term].codes_hi), terms[term].scale);
        }
    }
}

struct Nvfp4ColumnScaleEpilogue {
    const float* inverse;

    __device__ __forceinline__ float apply(int, int token, float value) const { return __fmul_rn(value, inverse[token]); }
};

template <int K, int Terms, Nvfp4ScaleLayout Layout = Nvfp4ScaleLayout::RowMajor>
void launch_nvfp4_column_terms_encode(const Tensor& x, const Nvfp4ColumnTerms& to, cudaStream_t stream) {
    const int columns = Layout == Nvfp4ScaleLayout::RowMajor ? x.ne[1] : nvfp4_a4_padded_tokens(x.ne[1], Layout);
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(columns)), dim3(256), 0, stream},
                                    nvfp4_column_terms_kernel<K, Terms, Layout>, static_cast<const __nv_bfloat16*>(x.data),
                                    to.codes, to.scales, to.inverse, to.code_plane, to.scale_plane, x.ne[1]));
}

inline Nvfp4A4Operands nvfp4_column_terms_operands(const Weight& w, const Nvfp4ColumnTerms& x, int tokens, int terms,
                                                   Nvfp4ScaleLayout layout) {
    return {x.codes,
            x.scales,
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            w.n,
            w.k,
            tokens,
            nvfp4_a16_alpha(w),
            layout,
            terms,
            x.code_plane,
            x.scale_plane};
}

// The GEMM over planes encoded in kNvfp4ColumnTermsTiled: the bits of launch_nvfp4_column_terms_gemm's.
void launch_nvfp4_column_terms_tma(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream);

template <int K, class Schedule>
void launch_nvfp4_column_terms_gemm(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    const Nvfp4A4Operands operands = nvfp4_column_terms_operands(w, x, y.ne[1], Schedule::kTerms, Nvfp4ScaleLayout::RowMajor);
    launch_nvfp4_a4_mma<Nvfp4ScheduleInstance<Schedule, K>>(operands,
                                                            LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                                            Nvfp4ColumnScaleEpilogue{x.inverse}, stream, {},
                                                            pdl::Dependency::Programmatic);
}

template <int Terms, int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
using Nvfp4TermsTile = Nvfp4A4MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg,
                                          Cache::cg, Terms>;

} // namespace infernix::ops::detail
