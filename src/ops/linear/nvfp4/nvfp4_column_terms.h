#pragma once

// LinearPolicy::AllowA4Residual on matrices whose release quantizes the weights only (Muse Glimmer 1.5's attention
// projections, DFlash2 drafters' MLPs), and on its calibrated MLP where a call asks for more than 4 bits: the activations as a sum of NVFP4 terms on the 4-bit tensor cores, at every width.
//
// A column x is scaled by a power of two p, exactly, and each group of 16 values is encoded as quantize_nvfp4_terms_k16
// does: term 0 the NVFP4 encoding, each later term the encoding of what the earlier ones left. p makes the group scales fit
// E4M3 whatever the column's magnitude; the output is divided by it. It puts the column's largest magnitude in [2^10, 2^11),
// or is a constant of a caller that knows a bound of its columns. The terms of a K64 step go into one FP32 chain over K, so a
// column's bits depend on neither the call's width nor its other columns.
//
// A kernel that computes the columns may encode them itself (nvfp4_column_encode.cuh) and save the projection a launch.

#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kNvfp4ColumnTerms = 2;
// Where 16 bits' precision is wanted: they leave about a thousandth of a column's values, less than the BF16 those are given in.
inline constexpr int kNvfp4FineTerms = 3;
// The planes of the tensor-map route (nvfp4_column_terms_tma.cu): whole tiles of 128 tokens, the padding zero.
inline constexpr auto kNvfp4ColumnTermsTiled = Nvfp4ScaleLayout::Tiled128;

struct Nvfp4ColumnTerms {
    std::uint8_t* codes      = nullptr; // [terms][tokens][K / 2], the tokens padded to whole tiles
    std::uint8_t* scales     = nullptr; // [terms][tokens][K / 16]
    float* inverse           = nullptr; // [tokens]: 1 / p
    std::int64_t code_plane  = 0;
    std::int64_t scale_plane = 0;
    int terms                = kNvfp4ColumnTerms;
};

template <class Arena>
Nvfp4ColumnTerms allocate_nvfp4_column_terms(Arena& arena, std::int32_t tokens, std::int32_t k, int terms = kNvfp4ColumnTerms) {
    tokens           = nvfp4_a4_padded_tokens(tokens, kNvfp4ColumnTermsTiled);
    const auto plane = [&](std::int32_t row_bytes) {
        return nvfp4_a4_checked_bytes(tokens, static_cast<std::size_t>(row_bytes));
    };
    const std::size_t codes = plane(k / 2), scales = plane(k / 16);
    const DeviceSpan c = arena.alloc_bytes(codes * terms, 256), s = arena.alloc_bytes(scales * terms, 256),
                     i = arena.alloc_bytes(plane(4), 256);
    return {static_cast<std::uint8_t*>(c.data), static_cast<std::uint8_t*>(s.data), static_cast<float*>(i.data),
            static_cast<std::int64_t>(codes), static_cast<std::int64_t>(scales), terms};
}

[[nodiscard]] inline std::size_t nvfp4_column_terms_bytes(std::int32_t tokens, std::int32_t k, int terms = kNvfp4ColumnTerms) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_column_terms(layout, tokens, k, terms);
    return layout.peak_bytes(1);
}

// The columns of x [K, T] BF16 as terms in `layout`, row-major or kNvfp4ColumnTermsTiled. `fixed`: every column's p, a power of
// two that keeps their magnitudes within 6 * 448; 0: each column's own. Three terms: K = 5120 and 1536, row-major, and
// K = 4096, 6656 and 19968 in both layouts. `reciprocal`, K = 19968: codes from one division a term and group instead of one a value,
// which differ where a value lies between two codes; the bytes a fused MLP writes for its product (nvfp4_rounded_mlp_fused.h).
void encode_nvfp4_column_terms(const Tensor& x, const Nvfp4ColumnTerms& to, Nvfp4ScaleLayout layout, float fixed, cudaStream_t stream,
                               bool reciprocal = false);

// The GEMM over planes encoded in kNvfp4ColumnTermsTiled: the bits of the row-major tiles. Three terms: K = 4096, 6656 and 19968.
void launch_nvfp4_column_terms_tma(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream);

// ops::linear under AllowA4Residual over columns that are encoded already: y [N, T] BF16. Up to nvfp4_column_terms_row_major(w)
// columns, whose planes are row-major; past them kNvfp4ColumnTermsTiled.
[[nodiscard]] std::int32_t nvfp4_column_terms_row_major(const Weight& w);
void linear_nvfp4_column_terms(const Nvfp4ColumnTerms& x, const Weight& w, Tensor& y, cudaStream_t stream);

} // namespace infernix::ops::detail
