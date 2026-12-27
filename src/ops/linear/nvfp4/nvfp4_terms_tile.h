#pragma once

// Two 4-bit terms a value for the few columns of a reply on Muse Glimmer 1.5's MLP: the arithmetic of nvfp4_column_terms.h, its scales, codes and FP32 sums, on
// tiles of nvfp4_f16.h's design, which take the time of reading the weights up to rounds of 64 columns (nvfp4_reply_tile.cuh). Of a projection's sums only the
// order differs: K slices are summed apart and joined in theirs. The gate and up projection has one, so its bits are those of nvfp4_column_terms.h; the down
// projection has three. A column's bits depend on nothing but the column: not on the call's width, nor on its place in it.
//
// The columns lie chunk by chunk of 128 values, each chunk's columns beside each other, both terms and their scales in one record of 144 bytes
// (nvfp4_terms_tile.cuh): the kernels that compute a projection's input write it so, and a tile copies a chunk of its columns at once.

#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_f16.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// The columns of one launch; a wider call takes several.
inline constexpr std::int32_t kNvfp4TermTileTokens = 128;
inline constexpr int kNvfp4TermRecordBytes = 144; // a column's 128 values

struct Nvfp4TermRecords {
    std::uint8_t* x     = nullptr; // [K / 128][stride][kNvfp4TermRecordBytes]
    float* inverse      = nullptr; // [columns]: 1 / p of nvfp4_column_terms.h
    std::int32_t stride = 0;       // columns, a multiple of 16
};

template <class Arena>
Nvfp4TermRecords allocate_nvfp4_term_records(Arena& arena, std::int32_t tokens, std::int32_t k) {
    const std::int32_t stride = nvfp4_f16_stride(tokens);
    const DeviceSpan x = arena.alloc_bytes(static_cast<std::size_t>(stride) * static_cast<std::size_t>(k / 128) * kNvfp4TermRecordBytes, 256),
                     i = arena.alloc_bytes(static_cast<std::size_t>(stride) * sizeof(float), 256);
    return {static_cast<std::uint8_t*>(x.data), static_cast<float*>(i.data), stride};
}
[[nodiscard]] inline std::size_t nvfp4_term_records_bytes(std::int32_t tokens, std::int32_t k) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_term_records(layout, tokens, k);
    return layout.peak_bytes(1);
}

// The columns of x [K, T] BF16, K = 6656 or 19968, a launch of its own: the codes and scales of encode_nvfp4_column_terms under the same `fixed`, with one division a
// value for K = 6656 and its `reciprocal` form for K = 19968.
void encode_nvfp4_term_records(const Tensor& x, const Nvfp4TermRecords& to, float fixed, cudaStream_t stream);

// y [N, T] BF16 = W x for the NVFP4 matrices of Muse Glimmer 1.5's MLP: [39936, 6656] and [6656, 19968].
void linear_nvfp4_term_records(const Nvfp4TermRecords& x, const Weight& w, Tensor& y, const Nvfp4F16Join& join, cudaStream_t stream);

// The whole of it: gate and up, the model's SwiGLU with its BF16 roundings, down. `product`: room for the [19968, T] product, all under
// nvfp4_static_terms_scale(down); its `inverse` is not written. The bits of linear_nvfp4_term_records(gate_up), the SwiGLU, encode_nvfp4_term_records under that scale and
// linear_nvfp4_term_records(down).
void rounded_mlp_nvfp4_term_records(const Nvfp4TermRecords& x, const Weight& gate_up, const Weight& down, const Nvfp4TermRecords& product, Tensor& out,
                                    const Nvfp4F16Join& join, cudaStream_t stream);

} // namespace infernix::ops::detail
